// Draft of the BIOE70077 paper, built on the IEEE template's styles (rl/make_doc.js).
// Grey italic text in [brackets] = placeholders to fill once round-2 runs are in.
const fs = require('fs');
const d = require('docx');
const {Document, Packer, Paragraph, TextRun, AlignmentType, HeadingLevel, SectionType, Table, TableRow, TableCell,
  WidthType, BorderStyle, TabStopType, ImageRun} = d;

const FONT = "Times New Roman";
const GREY = "7F7F7F";
const COLW = 4930;

const t = (text, o = {}) => new TextRun({text, ...o});
const it = (text) => new TextRun({text, italics: true});
const hint = (x) => new TextRun({text: `[${x}]`, italics: true, color: GREY});
// body("plain text", it("italic"), hint("pending")...) ; strings become plain runs
const runs = (parts) => parts.map(p => typeof p === "string" ? t(p) : p);
const body = (...parts) => new Paragraph({style: "Body", children: runs(parts)});
const item = (...parts) => new Paragraph({style: "Body", indent: {left: 200, hanging: 200}, children: runs(parts)});
const h1 = (num, x) => new Paragraph({heading: HeadingLevel.HEADING_1, children: [t(num ? `${num}. ${x}` : x, {smallCaps: true})]});
const h2 = (letter, x) => new Paragraph({heading: HeadingLevel.HEADING_2, children: [t(`${letter}. ${x}`, {italics: true})]});

const thin = {style: BorderStyle.SINGLE, size: 4, color: "000000"};
const none = {style: BorderStyle.NONE, size: 0, color: "FFFFFF"};

function table(widths, header, rows) {
  const total = widths.reduce((a, b) => a + b, 0);
  const cell = (content, i, o = {}) => new TableCell({
    width: {size: widths[i], type: WidthType.DXA},
    margins: {top: 30, bottom: 30, left: 60, right: 60},
    borders: {top: o.top || none, bottom: o.bottom || none, left: none, right: none},
    children: [new Paragraph({alignment: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER,
      children: (Array.isArray(content) ? content : [content]).map(c => typeof c === "string"
        ? t(c, {size: 15, bold: !!o.bold}) : c)})]
  });
  const out = [new TableRow({tableHeader: true, children: header.map((h, i) => cell(h, i, {bold: true, top: thin, bottom: thin}))})];
  rows.forEach((r, k) => out.push(new TableRow({children: r.map((c, i) => cell(c, i, {bottom: k === rows.length - 1 ? thin : undefined}))})));
  return new Table({width: {size: total, type: WidthType.DXA}, columnWidths: widths, alignment: AlignmentType.CENTER, rows: out});
}
const smallHint = (x) => new TextRun({text: `[${x}]`, italics: true, color: GREY, size: 15});

const tabCap = (roman, x) => [
  new Paragraph({style: "TableCap", children: [t(`TABLE ${roman}`, {smallCaps: true})]}),
  new Paragraph({style: "TableCap", spacing: {after: 80}, children: [t(x, {smallCaps: true})]}),
];
const fig = (file, wpx) => {
  const buf = fs.readFileSync(file); const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);  // PNG header size
  return new Paragraph({alignment: AlignmentType.CENTER, spacing: {before: 120, after: 40}, keepNext: true,
    children: [new ImageRun({type: "png", data: fs.readFileSync(file), transformation: {width: wpx, height: Math.round(wpx * h / w)}})]});
};
const figCap = (n, ...parts) => new Paragraph({style: "Caption", children: [t(`Fig. ${n}. `), ...runs(parts)]});
const eq = (expr, n) => new Paragraph({
  style: "Body", indent: {firstLine: 0}, spacing: {before: 80, after: 80},
  tabStops: [{type: TabStopType.CENTER, position: Math.round(COLW / 2)}, {type: TabStopType.RIGHT, position: COLW}],
  children: [t("\t"), t(expr, {italics: true}), t(`\t(${n})`)]
});
const ref = (n, x) => new Paragraph({style: "Ref", children: [t(`[${n}]\t`), t(x)]});

// ---------------- front matter ----------------
const front = [
  new Paragraph({style: "PaperTitle", children: [t("How Wrong Can Augmented Data Be? Physical Error in Goal-Relabelling Augmentation for Robotic Pushing")]}),
  new Paragraph({style: "Author", children: [t("Marco ", {size: 22}), hint("Surname")]}),
  new Paragraph({style: "Affil", children: [t("MSc Human and Biological Robotics, Department of Bioengineering", {italics: true})]}),
  new Paragraph({style: "Affil", children: [t("Imperial College London", {italics: true})]}),
  new Paragraph({style: "Affil", children: [t("CID: "), hint("your CID")]}),
  new Paragraph({style: "Affil", spacing: {after: 240}, children: [t("Code: https://github.com/marcohcw/rl-her-fetchpush")]}),
];

// ---------------- body ----------------
const main = [
  new Paragraph({style: "Abstract", children: [t("Abstract", {italics: true, bold: true}), t("—", {bold: true}),
    t("Reinforcement learning for robot manipulation needs large amounts of interaction data, and data augmentation is increasingly used to generate it synthetically. Corrado and Hanna (ICLR 2024) showed that dynamics-invariant goal relabelling (TranslateGoal) makes DDPG almost as data-efficient as collecting twice as much real data, but their analysis assumes that every augmented transition is physically exact. We first reproduce their PandaPush-v3 result at reduced scale (3 seeds): after 1.8\u00d710\u2075 updates, TranslateGoal reaches 0.89 \u00b1 0.04 test success against 0.88 \u00b1 0.08 for twice the real data and 0.29 \u00b1 0.09 without augmentation. We then add a controlled physical error to the augmented transitions, shifting the block\u2019s next position by Gaussian noise of standard deviation \u03c3, and sweep \u03c3 over 37 runs. Augmentation stops paying off at \u03c3* \u2248 0.28 cm, about 6% of the 5 cm success tolerance (\u03c3*/\u03b4 \u2248 0.06, seed-bootstrap 95% interval 0.04\u20130.11). The error does not lower performance smoothly: it turns learning into a gamble, with 3 of 8 runs learning at 0.2\u20130.3 cm and none of 9 at 0.5 cm or more. When the same error is confined to the outcome of pushes, 3 of 7 runs still learn at 1\u20132.5 cm, against 0 of 6 with error on every transition, a suggestive but not yet significant difference."),
    t(" Augmented data therefore helps only when its physics is accurate to well under the task tolerance, and errors that make resting objects move appear especially harmful.")]}),
  new Paragraph({style: "Abstract", spacing: {after: 160}, children: [t("Index Terms", {italics: true, bold: true}), t("—", {bold: true}),
    t("deep reinforcement learning, data augmentation, DDPG, robotic manipulation, goal-conditioned learning, reproducibility")]}),

  h1("I", "Introduction"),
  body("Reinforcement learning (RL) can learn robot manipulation skills from a reward signal alone, but it needs far more interaction than a physical robot can safely or cheaply provide. Data augmentation (DA) addresses this by generating additional training transitions from the ones already collected, and it is now used at industrial scale: NVIDIA’s sim-to-real workflow, for example, uses the Cosmos world model to generate augmented robot demonstrations, with physical plausibility checked by visual inspection [11]."),
  body("Corrado and Hanna [1] studied when dynamics-invariant augmentation helps model-free RL. On the panda-gym robot-arm tasks [3], their TranslateGoal augmentation, which relabels each transition with a new goal, made DDPG [4] almost as data-efficient as collecting twice as much real data. Their augmentations are exact by construction: a transition is copied only in ways that the true dynamics guarantee to be valid."),
  body("Augmentation in practice rarely has that guarantee. It relies on assumptions about symmetry or physics that hold only approximately, or on learned and generative models whose errors are unknown. Model-based RL has long studied when model-generated data can be trusted [7], and recent work bounds the effect of approximate symmetry on value functions [8], [9]. To our knowledge, however, no study has measured, in a controlled robotic task, how much physical error augmented transitions can carry before they stop helping."),
  body("We test the hypothesis that there is an error size σ* below which noisy augmentation still outperforms no augmentation and above which it performs worse, and that σ* is a small fraction of the task’s 5 cm success tolerance."),
  body("The contributions of this paper are:"),
  item("1) A scaled reproduction of the PandaPush-v3 result of [1] (Fig. 3 of [1]) using the authors’ code, with 3 seeds instead of 10, including the fixes needed to run the published code today."),
  item("2) NoisyTranslateGoal, a version of TranslateGoal whose augmented transitions carry a controlled error in the block’s position, evaluated against the exact augmentation and against no augmentation under matched budgets."),
  item("3) A comparison of two kinds of error: error on every transition, and error only on the outcome of pushes, which suggests that errors that make resting objects move are the most harmful."),
  body("We find that exact augmentation reaches 0.89 \u00b1 0.04 success, that augmentation stops paying off at \u03c3* \u2248 0.28 cm (6% of the tolerance), that above this error no run learned within the budget, and that error confined to push outcomes leaves learning possible even at 2.5 cm."),

  h1("II", "Related Work"),
  h2("A", "Data Augmentation in Reinforcement Learning"),
  body("Augmentation in RL takes two main forms. Image augmentations such as random crops and colour jitter make pixel-based agents more data-efficient without changing the underlying dynamics [12]. Transition augmentations instead create new (state, action, next state) tuples. Hindsight Experience Replay (HER) relabels goals with ones the agent actually reached [5]; counterfactual data augmentation (CoDA) recombines locally independent parts of transitions [13]. Corrado and Hanna [1] separated three factors behind the success of dynamics-invariant augmentation: added state-action coverage, added reward density, and how often each augmented transition is reused. They found coverage mattered more than reward density. All of these methods assume that the generated transitions are physically valid."),
  h2("B", "Imperfect Synthetic Data"),
  body("Model-based methods such as MBPO [7] train policies on transitions generated by a learned dynamics model and limit rollout length because model error compounds. Simulation-lemma bounds relate transition error to value error [9]. Approximately equivariant networks handle tasks whose symmetries hold only approximately by relaxing the network architecture rather than the data [8]. Injecting random noise into states, rewards or dynamics can even improve returns at low noise rates [14]. None of these measures how an exact model-free augmentation degrades as its transitions become physically wrong, which is the question we study."),
  h2("C", "Robotic Manipulation Benchmarks and Evaluation"),
  body("panda-gym [3] provides goal-conditioned Franka Emika Panda tasks in PyBullet and is widely used as a reproducible manipulation benchmark. Sim-to-real work trains such policies in simulation with randomised dynamics and transfers them to real robots [10], which is where synthetic and augmented data are most attractive. For evaluation we follow [1] and [6] in reporting interquartile or mean success with explicit uncertainty across seeds. Our work sits directly on top of [1]: same code, task and algorithm, with one controlled change to the augmentation."),

  h1("III", "Methodology"),
  body("We use the implementation of [1] [2] (commit 7997192) unchanged, except for the compatibility fixes in Section IV-A and the new augmentation in Section III-C, which is our own."),
  h2("A", "Problem Formulation"),
  body("PandaPush-v3 is a goal-conditioned Markov decision process. The observation sₜ (18 dimensions) holds the end-effector position and velocity and the block’s position, orientation and velocities; the goal g is a target block position on the table. The action aₜ ∈ [−1, 1]³ moves the end effector by up to 5 cm per step, with the gripper closed. The reward is sparse: rₜ = 0 if the block is within 5 cm of g and −1 otherwise. Episodes last at most 50 steps and end early on success, and the discount factor is γ = 0.95. The agent maximises the expected return"),
  eq("Gₜ = Σₖ γᵏ rₜ₊ₖ₊₁", 1),
  h2("B", "Source Method"),
  body("DDPG [4] learns a deterministic actor μθ(s, g) and a critic Qφ(s, g, a) that estimates the expected return of action a. Transitions are stored in a replay buffer, and the critic is trained to minimise the squared temporal-difference error against slowly updated target networks μθ′ and Qφ′:"),
  eq("y = rₜ + γ(1 − dₜ) Qφ′(sₜ₊₁, g, μθ′(sₜ₊₁, g))", 2),
  body("where dₜ marks a terminal step. The actor is updated to maximise Qφ(s, g, μθ(s, g)), and the target networks follow the online networks with step τ = 0.05. Exploration adds Gaussian noise (standard deviation 0.2) to actions and takes a uniformly random action with probability 0.3."),
  body("TranslateGoal [1] copies each real transition (sₜ, aₜ, sₜ₊₁, g), replaces g with a goal g′ drawn uniformly from the goal region, and recomputes the reward for g′. Because the block’s motion does not depend on where the goal is, every copy is physically exact. Copies go into a separate buffer, and each update uses a batch of b real and αb augmented transitions, with b = 256 and update ratio α = 1."),
  h2("C", "Proposed Contribution"),
  body("NoisyTranslateGoal adds a known physical error to each augmented copy before its goal is relabelled. The block’s next position on the table plane is shifted by Gaussian noise,"),
  eq("p̃ₜ₊₁ = pₜ₊₁ + ε,   ε ~ N(0, σ²I₂)", 3),
  body("and the reward for the new goal is computed from the shifted position p̃ₜ₊₁. Real transitions are never changed, and σ = 0 recovers TranslateGoal exactly. A second variant applies the error only where the block moved by more than 1 mm in the real transition, so resting blocks stay exact; it models an augmentation or learned model that gets contact outcomes slightly wrong but knows that an untouched block stays still. Both are about 40 lines added to the augmentation module of [1]."),
  body("We report σ both in centimetres and relative to the success tolerance δ = 5 cm. The reward compares the block position with the goal at this tolerance, so σ/δ sets how often an error flips a recomputed reward; the ratio is therefore the natural way to compare tasks with different tolerances."),
  body("If augmentation helps by reducing the variance of the critic’s targets, a small error should keep most of the benefit, while a larger error should add enough bias to make augmented data worse than none. We therefore expect success to fall with σ and to cross the no-augmentation baseline at some σ*, and we expect error on pushes only to be tolerated better than error on every transition."),

  h1("IV", "Experimental Design"),
  h2("A", "Environment and Baseline"),
  body("We use PandaPush-v3 from the authors’ panda-gym fork (branch sb3, commit 3fed800) in PyBullet. The baseline is the Push panel of Fig. 3 in [1]: DDPG with no extra data (x1), with twice as much real data between updates (x2 policy data), and with one TranslateGoal copy per real transition (x2 TranslateGoal)."),
  body("The published code does not run as released. Its library submodule points to Stable-Baselines3 [15] 1.6.1a0, but the code needs a class that existed only from September to November 2022, so we pin Stable-Baselines3 to commit 5ef10c8. It also needs numpy below 1.24, an unused import of dm_control is removed, and a short adapter bridges the gymnasium interface of the panda-gym fork and the older gym interface of the training code. The repository has no command for Fig. 3, so arguments follow the paper’s text."),
  body("We scale down in three ways: 3 to 5 seeds instead of 10, only the Push task, and, for the contribution runs, 4\u00d710\u2075 environment steps (2\u00d710\u2075 updates) instead of 6\u00d710\u2075, since exact augmentation reaches about 0.9 success by 1.8\u00d710\u2075 updates."),
  h2("B", "Variables and Controls"),
  body("The independent variables are the error size \u03c3 \u2208 {0, 0.2, 0.3, 0.5, 1, 2.5} cm and the error type: every augmented transition, or push outcomes only (tested at 1 and 2.5 cm). The dependent variables are test success rate over training, success at 1.8\u00d710\u2075 updates, and whether a run learned (success \u2265 0.5 at 1.8\u00d710\u2075 updates). The controls are x1 (no augmentation) and \u03c3 = 0 (exact TranslateGoal). All conditions use the same hyperparameters, budget and evaluation protocol, with no per-condition tuning."),
  h2("C", "Evaluation Protocol"),
  body("Every 10\u2074 environment steps the deterministic policy is evaluated on 80 episodes, and the success rate is the fraction that end with the block within 5 cm of the goal. Each condition is run with 3 to 5 seeds. Curves are smoothed over 3 evaluations and reported as mean \u00b1 one standard deviation across seeds; success at 1.8\u00d710\u2075 updates is the mean of the 5 evaluations nearest that point. Because outcomes turned out to be bimodal, we also count the runs that learned and compare counts with Fisher\u2019s exact test and success values with the Mann\u2013Whitney U test. The break-even error \u03c3* is where the mean success crosses the no-augmentation mean, by linear interpolation, with a 95% interval from 5,000 bootstrap resamples of the seeds."),
  h2("D", "Hyperparameters and Compute"),
  body("Table II lists the hyperparameters, taken unchanged from [1]. Runs used Kaggle CPU sessions (4 vCPUs, one core per run) with Python 3.11, PyTorch (CPU) and the library versions above. A 6\u00d710\u2075-step run took 5 to 11 hours depending on load; the 37 runs reported here used 227 run-hours, one CPU core each."),
  ...tabCap("II", "DDPG hyperparameters (PandaPush-v3)"),
  table([2300, 2300], ["Setting", "Value"], [
    ["Actor and critic", "3 layers × 256 units"], ["Learning rate", "1×10⁻³ (Adam)"], ["Discount γ", "0.95"],
    ["Target step τ", "0.05"], ["Batch size b", "256 real (+ αb augmented)"], ["Replay buffer", "10⁶ transitions"],
    ["Updates", "1 per 2 env steps, after 1,000 steps"], ["Exploration", "noise 0.2; random action p = 0.3"]]),
  new Paragraph({style: "Body", spacing: {after: 120}, children: []}),

  h1("V", "Results"),
  h2("A", "Baseline Reproduction"),
  body("The reproduction recovers the result of [1] (Fig. 1, Table I). After 1.8×10⁵ updates, x2 TranslateGoal reaches 0.89 ± 0.04 success and x2 policy data 0.88 ± 0.08, against 0.29 ± 0.09 for x1. Both doubled-data conditions reach 50% success in about 1.1–1.2×10⁵ updates, while x1 needs about 2.7×10⁵. The ordering matches [1]: x2 policy data ≈ x2 TranslateGoal ≫ x1. Read from Fig. 3 of [1], x1 reaches about 0.65 at 3×10⁵ updates; ours reaches 0.46–0.55, somewhat slower. In our runs TranslateGoal matches twice the real data almost exactly, whereas [1] shows it slightly behind."),
  fig("fig1_baseline.png", 310),
  figCap(1, "Reproduced PandaPush-v3 baseline of [1] (Fig. 3, Push). Test success rate (80 episodes per evaluation) against gradient updates for DDPG with no extra data (x1), twice the real data (x2 policy) and one TranslateGoal copy per real transition. Lines: mean of 3 seeds; bands: ±1 s.d. Curves end at the shortest run of each condition (two TranslateGoal seeds stopped at 1.85×10⁵ updates)."),
  h2("B", "Baseline vs. Contribution"),
  body("Adding error to every augmented transition removes the benefit quickly (Fig. 2, Table I). At \u03c3 = 0.5 cm success after 1.8\u00d710\u2075 updates is 0.20 \u00b1 0.04, and at 1 cm 0.16 \u00b1 0.08, against 0.89 \u00b1 0.04 for exact augmentation and 0.29 \u00b1 0.09 for no augmentation. No run with \u03c3 \u2265 0.5 cm reached 50% success (0 of 9), and at 2.5 cm success stays at the 0.08\u20130.11 chance level, the rate at which the block starts within 5 cm of the goal."),
  body("Below 0.5 cm the outcome becomes a gamble (Fig. 4). At \u03c3 = 0.2 cm, two of five seeds matched exact augmentation (0.84 and 0.89) while the other three stayed at 0.28\u20130.46; at 0.3 cm one of three learned (0.57) and two stayed at chance (0.07). The mean success crosses the no-augmentation level at \u03c3* \u2248 0.28 cm (seed-bootstrap 95% interval 0.22\u20130.54 cm), or \u03c3*/\u03b4 \u2248 0.06 (0.04\u20130.11) relative to the 5 cm tolerance (Fig. 3). Above this error augmented data is, on average, no better than none."),
  body("Error confined to push outcomes is less harmful. With the error applied only where the block moved, success is 0.43 \u00b1 0.29 at 1 cm (4 seeds) and 0.57 \u00b1 0.43 at 2.5 cm (3 seeds). Across both sizes, 3 of 7 push-only runs learned against 0 of 6 runs with error on every transition (Fisher\u2019s exact test p = 0.19; Mann\u2013Whitney U on success p = 0.07; means 0.49 versus 0.13). The direction is consistent, but with these seed counts the difference is not significant, and push-only error did not get worse from 1 to 2.5 cm."),
  fig("fig2_error.png", 310),
  figCap(2, "Test success with error added to every augmented transition (NoisyTranslateGoal, \u03b1 = 1), compared with exact TranslateGoal (\u03c3 = 0) and no augmentation (x1), up to 2\u00d710\u2075 updates. \u03c3 is the standard deviation of the shift applied to the block\u2019s next x and y position in each augmented copy. Lines: mean over n seeds; bands: \u00b11 s.d."),
  fig("fig3_error_curve.png", 310),
  figCap(3, "Success after 1.8\u00d710\u2075 updates against the error in the augmented block position, relative to the success tolerance (\u03c3/\u03b4, bottom axis; \u03c3 in cm, top axis). Light dots: single seeds; markers and bars: mean \u00b1 1 s.d. (3\u20135 seeds per point; push-only points offset slightly right). Grey band: no augmentation, mean \u00b1 1 s.d. Dashed line: break-even error \u03c3* where the every-copy mean crosses the no-augmentation mean (seed-bootstrap 95% interval 0.04\u20130.11 of \u03b4)."),
  fig("fig4_seeds.png", 310),
  figCap(4, "Every seed\u2019s learning curve for four error conditions (top: error on every augmented copy; bottom: error on push outcomes only), with the three no-augmentation seeds in grey. Runs either take off or stay near chance, so means hide a bimodal outcome."),
  ...tabCap("I", "Test success at 1.8\u00d710\u2075 updates (mean \u00b1 s.d. over n seeds) and runs that learned (success \u2265 0.5 by then)"),
  table([1950, 350, 1300, 1150], ["Condition", "n", "Success", "Learned"], [
    ["x1 (no augmentation)", "3", "0.29 \u00b1 0.09", "0/3"],
    ["x2 policy data", "3", "0.88 \u00b1 0.08", "3/3"],
    ["TranslateGoal, \u03c3 = 0", "3", "0.89 \u00b1 0.04", "3/3"],
    ["\u03c3 = 0.2 cm", "5", "0.55 \u00b1 0.30", "2/5"],
    ["\u03c3 = 0.3 cm", "3", "0.24 \u00b1 0.29", "1/3"],
    ["\u03c3 = 0.5 cm", "3", "0.20 \u00b1 0.04", "0/3"],
    ["\u03c3 = 1 cm", "3", "0.16 \u00b1 0.08", "0/3"],
    ["\u03c3 = 2.5 cm", "3", "0.09 \u00b1 0.02", "0/3"],
    ["\u03c3 = 1 cm, pushes only", "4", "0.43 \u00b1 0.29", "1/4"],
    ["\u03c3 = 2.5 cm, pushes only", "3", "0.57 \u00b1 0.43", "2/3"],
  ]),
  new Paragraph({style: "Body", spacing: {after: 120}, children: []}),

  h1("VI", "Discussion"),
  body("The reproduction supports the central claim of [1]: on Push, exact goal relabelling gives almost the same speed-up as doubling the real data. That it matched the doubled real data even more closely here than in [1] is within what 3 seeds can resolve."),
  body("The main finding is how little error augmented data tolerates: about 0.28 cm, or 6% of the success tolerance. A likely reason is that the error is added to every augmented transition, while in most real transitions the arm is not touching the block and the block does not move. The augmented data therefore shows resting blocks jumping by a few millimetres, which contradicts the real data and makes the critic\u2019s targets inconsistent, so that bias outweighs the variance reduction that makes augmentation useful. The push-only variant, which keeps resting blocks exact, still learned in 3 of 7 runs at 1\u20132.5 cm, consistent with this explanation, although not yet significant."),
  body("The bimodal outcomes (Fig. 4) suggest that error does not simply slow learning down but decides whether a run ever escapes the sparse-reward plateau: a run that by chance gathers enough successes early can learn despite the error, while the others never do. This also explains the large spread at 0.2\u20130.3 cm and why the mean is a poor summary there; the share of runs that learn is the more informative measure. Other explanations remain open: the noise also changes the next-state inputs of the networks, not only their targets, and the recomputed rewards change near the goal. We also tried an update ratio of \u03b1 = 0.5: even without error, it learned in only one of three seeds (0.72 versus 0.14 and 0.06), so we do not draw conclusions about \u03b1."),

  h1("VII", "Limitations"),
  body("The study uses one task, one algorithm and 3 to 5 seeds per condition. Outcomes are bimodal, so means have wide uncertainty, and the push-only comparison (p = 0.07\u20130.19) needs more seeds to be conclusive; \u03c3* is an interpolation between tested values. Expressing it relative to the tolerance (\u03c3*/\u03b4 \u2248 0.06) is a way to compare tasks, but whether the same ratio holds for other tasks or tolerances is untested. The error is synthetic Gaussian noise on the block position, not the structured error of a real learned or generative model, and all results are in simulation. Several baseline runs were cut short by the 11-hour session limit, the values of [1] are read by eye from its figure, and the published code needed reconstructed library versions, which may differ from the ones the authors used."),

  h1("VIII", "Conclusion"),
  body("We reproduced the PandaPush result of [1] at reduced scale: exact goal-relabelling augmentation nearly matches twice the real data. We then showed that this benefit is fragile: augmented data stops paying off at a position error of about 0.28 cm, 6% of the success tolerance, and beyond 0.5 cm no run learned within the budget. Error does not degrade learning gradually but makes it a gamble, and error confined to push outcomes appears much less harmful than error that makes resting objects move. Augmented and generated robot data should therefore be checked for physical accuracy well below the task tolerance, and especially for objects that move when they should not, before it is mixed into training."),

  h1("", "Code and Data Availability"),
  body("Code, configurations, Kaggle notebooks, evaluation curves and logs: https://github.com/marcohcw/rl-her-fetchpush. The reproduction kit (setup script, patches for the code of [1], launcher and plotting) is in external/corrado2024/. ", hint("Tag the release that matches this submission and give the commit; list the supplementary zip contents.")),

  h1("", "Acknowledgment"),
  body("I used Claude (Opus 5.5, Anthropic, https://claude.ai) to search the literature, fix and run the code, design and run the experiments, analyse the results, make the figures and draft this paper. ", hint("Edit to match what you did yourself."), " I confirm that the submitted work is my own and that every reported result comes from my own logged runs."),
  body("Tools used through Claude: the Claude Science plugin (Anthropic) for analysis and figures; the Lacuna Research connector (Tiptree Systems) for literature search. Compute: Kaggle CPU notebooks. ", hint("Add any collaboration with other students, or state none.")),

  h1("", "References"),
  ref(1, "N. E. Corrado and J. P. Hanna, “Understanding when dynamics-invariant data augmentations benefit model-free reinforcement learning updates,” in Proc. Int. Conf. Learn. Represent. (ICLR), 2024."),
  ref(2, "Badger-RL, “UnderstandingDataAugmentationForRL,” GitHub, 2024. [Online]. Available: https://github.com/Badger-RL/UnderstandingDataAugmentationForRL (commit 7997192)."),
  ref(3, "Q. Gallouédec, N. Cazin, E. Dellandréa, and L. Chen, “panda-gym: Open-source goal-conditioned environments for robotic learning,” in NeurIPS Workshop on Robot Learning, 2021, arXiv:2106.13687."),
  ref(4, "T. P. Lillicrap et al., “Continuous control with deep reinforcement learning,” in Proc. ICLR, 2016."),
  ref(5, "M. Andrychowicz et al., “Hindsight experience replay,” in Adv. Neural Inf. Process. Syst. (NeurIPS), 2017."),
  ref(6, "R. Agarwal, M. Schwarzer, P. S. Castro, A. Courville, and M. G. Bellemare, “Deep reinforcement learning at the edge of the statistical precipice,” in Adv. NeurIPS, 2021."),
  ref(7, "M. Janner, J. Fu, M. Zhang, and S. Levine, “When to trust your model: Model-based policy optimization,” in Adv. NeurIPS, 2019."),
  ref(8, "J. Y. Park, S. Bhatt, S. Zeng, L. L. S. Wong, A. Koppel, S. Ganesh, and R. Walters, “Approximate equivariance in reinforcement learning,” in Proc. Int. Conf. Artif. Intell. Stat. (AISTATS), 2025."),
  ref(9, "S. Lobel and R. Parr, “An optimal tightness bound for the simulation lemma,” arXiv:2406.16249, 2024."),
  ref(10, "X. B. Peng, M. Andrychowicz, W. Zaremba, and P. Abbeel, “Sim-to-real transfer of robotic control with dynamics randomization,” in Proc. IEEE Int. Conf. Robot. Autom. (ICRA), 2018."),
  ref(11, "NVIDIA, “Strategy 3: Augmenting datasets with Cosmos,” Sim-to-real SO-101 learning path, 2026. [Online]. Available: https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/14-strategy3-cosmos.html"),
  ref(12, "M. Laskin, K. Lee, A. Stooke, L. Pinto, P. Abbeel, and A. Srinivas, “Reinforcement learning with augmented data,” in Adv. NeurIPS, 2020."),
  ref(13, "S. Pitis, E. Creager, and A. Garg, “Counterfactual data augmentation using locally factored dynamics,” in Adv. NeurIPS, 2020."),
  ref(14, "R. Khraishi and R. Okhrati, “Simple noisy environment augmentation for reinforcement learning,” arXiv:2305.02882, 2023."),
  ref(15, "A. Raffin, A. Hill, A. Gleave, A. Kanervisto, M. Ernestus, and N. Dormann, “Stable-Baselines3: Reliable reinforcement learning implementations,” J. Mach. Learn. Res., vol. 22, no. 268, pp. 1–8, 2021."),
];

const page = {size: {width: 11906, height: 16838}, margin: {top: 1080, bottom: 1440, left: 900, right: 900}};
const doc = new Document({
  creator: "Marco", title: "How Wrong Can Augmented Data Be? (draft)",
  styles: {
    default: {document: {run: {font: FONT, size: 20}}},
    paragraphStyles: [
      {id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Body", quickFormat: true, run: {font: FONT, size: 20}, paragraph: {alignment: AlignmentType.CENTER, spacing: {before: 160, after: 80}, keepNext: true, outlineLevel: 0}},
      {id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Body", quickFormat: true, run: {font: FONT, size: 20, italics: true}, paragraph: {spacing: {before: 120, after: 60}, keepNext: true, outlineLevel: 1}},
      {id: "Body", name: "Body Text IEEE", basedOn: "Normal", quickFormat: true, run: {font: FONT, size: 20}, paragraph: {alignment: AlignmentType.BOTH, indent: {firstLine: 204}, spacing: {before: 0, after: 0, line: 240}}},
      {id: "PaperTitle", name: "Paper Title", basedOn: "Normal", run: {font: FONT, size: 44}, paragraph: {alignment: AlignmentType.CENTER, spacing: {before: 0, after: 240}}},
      {id: "Author", name: "Author", basedOn: "Normal", run: {font: FONT, size: 22}, paragraph: {alignment: AlignmentType.CENTER, spacing: {before: 0, after: 40}}},
      {id: "Affil", name: "Affiliation", basedOn: "Normal", run: {font: FONT, size: 20}, paragraph: {alignment: AlignmentType.CENTER, spacing: {before: 0, after: 0}}},
      {id: "Abstract", name: "Abstract", basedOn: "Normal", run: {font: FONT, size: 18, bold: true}, paragraph: {alignment: AlignmentType.BOTH, indent: {firstLine: 204}, spacing: {before: 0, after: 80}}},
      {id: "Caption", name: "Caption", basedOn: "Normal", run: {font: FONT, size: 16}, paragraph: {alignment: AlignmentType.BOTH, spacing: {before: 40, after: 160}}},
      {id: "TableCap", name: "Table Caption", basedOn: "Normal", run: {font: FONT, size: 16}, paragraph: {alignment: AlignmentType.CENTER, spacing: {before: 120, after: 0}, keepNext: true}},
      {id: "Ref", name: "Reference", basedOn: "Normal", run: {font: FONT, size: 16}, paragraph: {alignment: AlignmentType.BOTH, indent: {left: 360, hanging: 360}, tabStops: [{type: TabStopType.LEFT, position: 360}], spacing: {before: 0, after: 40}}},
    ],
  },
  sections: [
    {properties: {page}, children: front},
    {properties: {page, type: SectionType.CONTINUOUS, column: {count: 2, space: 246, equalWidth: true}}, children: main},
  ],
});
Packer.toBuffer(doc).then(b => { fs.writeFileSync("Marco_RL_paper_draft.docx", b); console.log("ok"); });
