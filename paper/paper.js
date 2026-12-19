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
  new Paragraph({style: "PaperTitle", children: [t("When Augmented Data Is Only Approximately Valid: Measuring and Correcting Physical Error in Goal-Relabelling Augmentation")]}),
  new Paragraph({style: "Author", children: [t("Marco ", {size: 22}), hint("Surname")]}),
  new Paragraph({style: "Affil", children: [t("MSc Human and Biological Robotics, Department of Bioengineering", {italics: true})]}),
  new Paragraph({style: "Affil", children: [t("Imperial College London", {italics: true})]}),
  new Paragraph({style: "Affil", children: [t("CID: "), hint("your CID")]}),
  new Paragraph({style: "Affil", spacing: {after: 240}, children: [t("Code: https://github.com/marcohcw/rl-her-fetchpush")]}),
];

// ---------------- body ----------------
const main = [
  new Paragraph({style: "Abstract", children: [t("Abstract", {italics: true, bold: true}), t("—", {bold: true}),
    t("Data augmentation lets reinforcement learning (RL) agents train on synthetic transitions instead of costly robot interaction. Corrado and Hanna (ICLR 2024) showed that goal-relabelling augmentation makes DDPG almost as data-efficient as twice the real data, but only for dynamics-invariant augmentation, in which every synthetic transition is physically exact. In robotics, synthetic transitions from simulators, learned models and approximate symmetries are usually only approximately valid. We reproduce their PandaPush-v3 result (TranslateGoal 0.89 \u00b1 0.04 success after 1.8\u00d710\u2075 updates, twice the real data 0.88 \u00b1 0.08, no augmentation 0.29 \u00b1 0.09) and then make the augmentation deliberately invalid by a controlled amount, shifting the block\u2019s next position by Gaussian noise of standard deviation \u03c3. The benefit disappears at \u03c3* \u2248 0.28 cm, about 6% of the 5 cm success tolerance, and no run learned with 0.5 cm or more. An analysis of the learning target shows that the error acts almost entirely through the next state, not the reward: at \u03c3* only 0.6% of reward labels change, whereas every copy of a resting block now shows motion that the real data never contains. We therefore propose a locality-consistency correction that restores exact validity wherever a simple physical rule guarantees it (a resting block more than 10 cm from the gripper cannot move), a rule that held in 99.98% of the simulator steps it covers. "),
    hint("Result of the correction at 1 and 2.5 cm, from rounds 4\u20135.")]}),
  new Paragraph({style: "Abstract", spacing: {after: 160}, children: [t("Index Terms", {italics: true, bold: true}), t("—", {bold: true}),
    t("deep reinforcement learning, data augmentation, synthetic data, dynamics invariance, robotic manipulation, sim-to-real")]}),

  h1("I", "Introduction"),
  body("Reinforcement learning (RL) can learn robot manipulation from a reward signal alone, but it needs far more interaction than a physical robot can safely or cheaply provide. A common answer is to train on synthetic transitions: copies of real experience transformed by data augmentation (DA), or transitions produced by simulators, learned dynamics models and generative models. Such data is now produced at industrial scale; NVIDIA\u2019s sim-to-real workflow, for example, augments robot demonstrations with the Cosmos world model [11]."),
  body("Corrado and Hanna [1] asked when augmentation actually helps model-free RL. They call a transition valid if the true dynamics could produce it and its reward is correct, and an augmentation dynamics-invariant if it maps valid transitions only to valid ones. They restrict their study to such augmentations, noting that data which does not match the true dynamics can harm learning, but they do not test this. Within that scope, their TranslateGoal augmentation, which relabels each transition with a new goal, made DDPG [4] on the panda-gym Push task [3] almost as data-efficient as collecting twice as much real data."),
  body("In robotics, synthetic transitions are rarely exactly valid. Simulators differ from the real system, which is the sim-to-real gap that dynamics randomisation tries to bridge [10]; learned models make errors that grow over long predictions [7]; generative models produce transitions whose dynamics are only approximately right [16]; and symmetries such as translation or reflection usually hold only approximately [8]. Training on such data can hurt: adding unfiltered video-generated robot trajectories lowered simulated task success from 51% to 41% in recent work [17]. The assumption of exact validity is therefore the step at which the results of [1] meet practice, and it has not been measured."),
  body("This paper relaxes that assumption on the task of [1]. We ask how much physical error goal-relabelling augmentation tolerates before it stops helping, through which part of the learning update the error does its damage, and whether validity can be restored cheaply. Our contributions are:"),
  item("1) A scaled reproduction of the PandaPush-v3 result of [1] with the authors\u2019 code, including the fixes needed to run it today."),
  item("2) A controlled test of approximately valid augmentation: NoisyTranslateGoal adds a known error to the block\u2019s next position, and the benefit of augmentation disappears at \u03c3* \u2248 0.28 cm, about 6% of the success tolerance."),
  item("3) An analysis of where the error acts: it changes almost no rewards but makes resting blocks appear to move, and an ablation separating reward error from state error tests this."),
  item("4) A locality-consistency correction that restores exact validity for every augmented copy in which a resting block is out of the gripper\u2019s reach, using only the copy\u2019s own state."),

  h1("II", "Related Work"),
  h2("A", "Data Augmentation and Dynamics Invariance"),
  body("Augmentation in RL takes two main forms. Image augmentations such as random crops change what the agent sees without describing new physics [12]; [1] excludes them because they produce states that could never be observed. Transition augmentations create new (state, action, next state) tuples: Hindsight Experience Replay relabels goals with ones the agent reached [5], and counterfactual data augmentation (CoDA) recombines parts of transitions that do not interact [13]. Corrado and Hanna [1] study this second kind under the dynamics-invariance assumption and separate three factors behind its benefit: added state-action coverage, added reward density, and how often each augmented transition is reused. They list other properties of augmentation as future work; physical validity is the property we study."),
  h2("B", "Imperfect Synthetic Data"),
  body("Model-based RL trains on transitions generated by learned models. MBPO [7] uses an ensemble of models that each predict the next state as a Gaussian and limits predictions to a few steps because model error compounds; CoDA [13] found that training directly on samples from the same model it used for masks performed poorly, which it attributed to model bias. SynthER [16] generates whole transitions with a diffusion model and judges them by their dynamics error against the simulator, finding lower error than with simple noise-based augmentation. For robot data generated by video models, replay-consistency curation [17] filters trajectories by checking the robot\u2019s motion against a learned dynamics model; it does not check how objects move. Approximately equivariant networks [8] and simulation-lemma bounds [9] address approximate symmetry and model error in theory, and adding random noise to states or rewards can even help at low rates [14]. None of these measures how an exact model-free augmentation degrades as its transitions become physically wrong."),
  h2("C", "Locality as a Physical Prior"),
  body("CoDA [13] rests on local independence: objects that are far apart do not affect each other during a step. For the Fetch pushing tasks it used a hand-written rule that objects more than 10 cm apart are independent, and MoCoDA [18] builds the same structure into a learned dynamics model. We use this prior differently: not to create new transitions, but to correct the errors of transitions that already exist."),
  h2("D", "Benchmark and Evaluation"),
  body("panda-gym [3] provides goal-conditioned Franka Emika Panda tasks in PyBullet. We follow [1] and [6] in reporting success with explicit uncertainty across seeds, and add counts of runs that learn because outcomes turn out to be bimodal."),

  h1("III", "Methodology"),
  body("We use the implementation of [1] [2] (commit 7997192) with the compatibility fixes in Section IV-A. The augmentations in Sections III-C and III-E are our own additions to its augmentation module."),
  h2("A", "Problem Formulation"),
  body("PandaPush-v3 is a goal-conditioned Markov decision process. The observation sₜ (18 dimensions) holds the end-effector position and velocity and the block\u2019s position pₜ, orientation and velocities; the goal g is a target block position on the table. The action aₜ \u2208 [\u22121, 1]\u00b3 moves the end effector by up to 5 cm per step, with the gripper closed. The reward is 0 if the block is within \u03b4 = 5 cm of g and \u22121 otherwise; episodes last at most 50 steps, end early on success, and are discounted with \u03b3 = 0.95. The agent maximises"),
  eq("Gₜ = \u03a3ₖ \u03b3ᵏ rₜ₊ₖ₊₁", 1),
  h2("B", "Source Method and Validity"),
  body("DDPG [4] learns a deterministic actor \u03bc\u03b8(s, g) and a critic Q\u03c6(s, g, a). Transitions are stored in a replay buffer, and the critic is trained towards the target"),
  eq("y = r(sₜ₊₁, g) + \u03b3(1 \u2212 dₜ) Q\u03c6\u2032(sₜ₊₁, g, \u03bc\u03b8\u2032(sₜ₊₁, g))", 2),
  body("where dₜ marks a terminal step and primes denote slowly updated target networks (\u03c4 = 0.05). TranslateGoal [1] copies each real transition (sₜ, aₜ, sₜ₊₁, g), replaces g with a goal g\u2032 drawn uniformly from the goal region and recomputes the reward. Following [1], a transition is valid if the true dynamics can produce sₜ₊₁ from (sₜ, aₜ) and its reward is correct; TranslateGoal is dynamics-invariant because the block\u2019s motion does not depend on the goal. Copies go into a separate buffer, and each update uses b = 256 real and \u03b1b augmented transitions with \u03b1 = 1."),
  h2("C", "Controlled Invalidity"),
  body("NoisyTranslateGoal makes each copy invalid by a known amount. Before the goal is relabelled, the block\u2019s next position on the table plane is shifted,"),
  eq("p\u0303ₜ₊₁ = pₜ₊₁ + \u03b5,   \u03b5 ~ N(0, \u03c3\u00b2I\u2082)", 3),
  body("and the reward is computed from p\u0303ₜ₊₁. Real transitions are never changed, and \u03c3 = 0 recovers TranslateGoal. This is the error of a one-step model prediction made from a real state, with a Gaussian next-state error as in the probabilistic models of MBPO [7], but with the mean exact, so that only the size of the error varies. Three variants locate the damage. Push-only error is added only where the block moved by more than 1 mm in the real transition; it uses the true outcome and is therefore an oracle. Reward-only error computes the reward from p\u0303ₜ₊₁ but stores the true next state, and state-only error stores p\u0303ₜ₊₁ but computes the reward from the true position."),
  h2("D", "Where the Error Acts"),
  body("A noisy copy can change the target (2) through two channels. Through the reward, the success label flips only when the noise moves the block across the 5 cm boundary. With block and goal uniform in the 30 \u00d7 30 cm task region, a Monte Carlo estimate over 2\u00d710\u2076 copies gives a flipped label in 0.6% of copies at \u03c3 = 0.28 cm and 2.2% at 1 cm, against 7.5% of copies that are successes at all. Through the next state, by contrast, every copy is affected. Most real transitions show a resting block: the arm is elsewhere and the block\u2019s displacement is exactly zero. Their copies instead show the block moving by about 1.25\u03c3 on average (0.35 cm at \u03c3 = 0.28 cm), a quarter of a typical push, whose median displacement in our simulator check was 1.5 cm per step. The augmented half of every batch therefore teaches the critic that blocks move without being touched, which contradicts the real half."),
  body("This gives two hypotheses. H1: the error harms learning through the next state, not the reward, so state-only error should reproduce the damage and reward-only error should not. H2: the harmful part is the motion of objects that nothing touches, so removing the error from those copies alone should restore much of the benefit. The push-only results (Section V-C) are consistent with H2; the ablation and the correction below test both."),
  h2("E", "Locality-Consistency Correction"),
  body("The correction restores validity wherever a physical rule guarantees it. For each noisy copy, if the block is at rest (planar speed below 1 cm/s) and the end effector is more than d = 10 cm from the block in sₜ, the arm cannot touch the block within one step, so its next position must equal its current one:"),
  eq("p\u0303ₜ₊₁ \u2190 pₜ   if \u2016eₜ \u2212 pₜ\u2016 > d and \u2016vₜ\u2016 < 1 cm/s", 4),
  body("where eₜ is the end-effector position and vₜ the block\u2019s velocity. All other copies keep their error. The threshold follows the locality rule of CoDA [13]. Unlike the push-only oracle, the correction uses only the copy\u2019s own current state, so it applies to any generator that starts from a known state. We checked the rule in the simulator over 300 episodes of random and scripted pushing (10,727 steps): it covered 48.2% of steps, and in those the block moved by more than 1 mm only once (by 2.45 mm). Without the speed condition the rule failed in 12.3% of covered steps, because a block keeps sliding after it is hit. The training runs log the share of augmented copies the correction changes."),

  h1("IV", "Experimental Design"),
  h2("A", "Environment and Baseline"),
  body("We use PandaPush-v3 from the authors\u2019 panda-gym fork (branch sb3, commit 3fed800) in PyBullet. The baseline is the Push panel of Fig. 3 in [1]: DDPG with no extra data (x1), with twice as much real data between updates (x2 policy data), and with one TranslateGoal copy per real transition."),
  body("The published code does not run as released. Its library submodule points to Stable-Baselines3 [15] 1.6.1a0, but the code needs a class that existed only from September to November 2022, so we pin Stable-Baselines3 to commit 5ef10c8. It also needs numpy below 1.24, an unused import of dm_control is removed, and a short adapter bridges the gymnasium interface of the panda-gym fork and the older gym interface of the training code. Arguments follow the paper\u2019s text, as the repository has no command for Fig. 3."),
  body("We scale down in two ways: fewer seeds than the 10 of [1] (3 to 10 per condition, Table I), and only the Push task. Contribution runs use 4\u00d710\u2075 environment steps (2\u00d710\u2075 updates) instead of 6\u00d710\u2075, since exact augmentation reaches about 0.9 success by 1.8\u00d710\u2075 updates."),
  h2("B", "Variables and Controls"),
  body("The independent variables are the error size \u03c3 \u2208 {0, 0.2, 0.3, 0.5, 1, 2.5} cm and the treatment of the error: on every copy, on push outcomes only (oracle), on the reward only, on the next state only, or on every copy followed by the locality-consistency correction. The dependent variables are test success over training, success at 1.8\u00d710\u2075 updates, and whether a run learned (success \u2265 0.5 at that point). The controls are no augmentation (x1) and exact TranslateGoal (\u03c3 = 0). All conditions share the same hyperparameters, budget and evaluation, with no per-condition tuning. Before running the correction we fixed its success criterion: at least 6 of 10 runs learning at 1 and 2.5 cm, against 0 of 6 without it, which gives p = 0.034 in Fisher\u2019s exact test."),
  h2("C", "Evaluation Protocol"),
  body("Every 10\u2074 environment steps the deterministic policy is evaluated on 80 episodes, and the success rate is the fraction ending with the block within 5 cm of the goal. Curves are smoothed over 3 evaluations and reported as mean \u00b1 one standard deviation across seeds; success at 1.8\u00d710\u2075 updates is the mean of the 5 evaluations nearest that point. Because outcomes are bimodal, we also count runs that learned and compare counts with Fisher\u2019s exact test and success values with the Mann\u2013Whitney U test. The break-even error \u03c3* is where mean success crosses the no-augmentation mean, by linear interpolation, with a 95% interval from 5,000 bootstrap resamples of the seeds."),
  h2("D", "Hyperparameters and Compute"),
  body("Table II lists the hyperparameters, unchanged from [1]. Runs used Kaggle CPU sessions (4 vCPUs, one core per run, two runs at a time) with Python 3.11 and PyTorch (CPU). A 4\u00d710\u2075-step run took about 4 to 5 hours. ", hint("Update the total number of runs and run-hours once all rounds are in (37 runs and 227 run-hours before round 4).")),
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
  h2("B", "How Much Invalidity Augmentation Tolerates"),
  body("Adding error to every augmented copy removes the benefit quickly (Fig. 2, Table I). At \u03c3 = 0.5 cm success after 1.8\u00d710\u2075 updates is 0.20 \u00b1 0.04, and at 1 cm 0.16 \u00b1 0.08, against 0.89 \u00b1 0.04 for exact augmentation and 0.29 \u00b1 0.09 for none. No run with \u03c3 \u2265 0.5 cm reached 50% success (0 of 9), and at 2.5 cm success stays at the 0.08\u20130.11 chance level, the rate at which the block starts within 5 cm of the goal."),
  body("Below 0.5 cm the outcome becomes a gamble (Fig. 4). At \u03c3 = 0.2 cm, two of five seeds matched exact augmentation (0.84 and 0.89) while three stayed at 0.28\u20130.46; at 0.3 cm one of three learned (0.57). Mean success crosses the no-augmentation level at \u03c3* \u2248 0.28 cm (seed-bootstrap 95% interval 0.22\u20130.54 cm), or \u03c3*/\u03b4 \u2248 0.06 (0.04\u20130.11) of the 5 cm tolerance (Fig. 3). Above this error, augmented data is on average no better than none."),
  fig("fig2_error.png", 310),
  figCap(2, "Test success with error added to every augmented transition (NoisyTranslateGoal, \u03b1 = 1), compared with exact TranslateGoal (\u03c3 = 0) and no augmentation (x1), up to 2\u00d710\u2075 updates. \u03c3 is the standard deviation of the shift applied to the block\u2019s next x and y position in each augmented copy. Lines: mean over n seeds; bands: \u00b11 s.d."),
  fig("fig3_error_curve.png", 310),
  figCap(3, "Success after 1.8\u00d710\u2075 updates against the error in the augmented block position, relative to the success tolerance (\u03c3/\u03b4, bottom axis; \u03c3 in cm, top axis). Light dots: single seeds; markers and bars: mean \u00b1 1 s.d. (3\u20135 seeds per point; push-only points offset slightly right). Grey band: no augmentation, mean \u00b1 1 s.d. Dashed line: break-even error \u03c3* where the every-copy mean crosses the no-augmentation mean (seed-bootstrap 95% interval 0.04\u20130.11 of \u03b4)."),
  h2("C", "Where the Error Acts"),
  body("The reward channel cannot explain the damage: at \u03c3* only 0.6% of copies receive a different reward label (Section III-D), yet mean success has already fallen to the level of no augmentation. Error confined to push outcomes, which leaves resting blocks exact, is less harmful: success is 0.43 \u00b1 0.29 at 1 cm (4 seeds) and 0.57 \u00b1 0.43 at 2.5 cm (3 seeds), and across both sizes 3 of 7 push-only runs learned against 0 of 6 with error on every copy (Fisher p = 0.19; Mann\u2013Whitney U on success p = 0.07). The direction supports H2, but these seed counts cannot establish it. ", hint("Reward-only vs state-only error at 1 cm (round 6): expected per H1, state-only \u2248 every-copy and reward-only \u2248 exact augmentation.")),
  fig("fig4_seeds.png", 310),
  figCap(4, "Every seed\u2019s learning curve for four error conditions (top: error on every augmented copy; bottom: error on push outcomes only), with the three no-augmentation seeds in grey. Runs either take off or stay near chance, so means hide a bimodal outcome."),
  h2("D", "Locality-Consistency Correction"),
  body(hint("Rounds 4\u20135 (10 seeds each at \u03c3 = 1 and 2.5 cm): success and runs that learned with the correction, against every-copy error (0 of 6 so far) and the push-only oracle (3 of 7); share of copies corrected during training; whether the pre-set criterion (\u2265 6 of 10 learning) was met; a figure of success against \u03c3 for the three treatments.")),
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
    ["\u03c3 = 1 cm, pushes only (oracle)", "4", "0.43 \u00b1 0.29", "1/4"],
    ["\u03c3 = 2.5 cm, pushes only (oracle)", "3", "0.57 \u00b1 0.43", "2/3"],
    [[smallHint("\u03c3 = 1 cm, corrected")], "\u2013", "\u2013", "\u2013"],
    [[smallHint("\u03c3 = 2.5 cm, corrected")], "\u2013", "\u2013", "\u2013"],
    [[smallHint("\u03c3 = 1 cm, reward only")], "\u2013", "\u2013", "\u2013"],
    [[smallHint("\u03c3 = 1 cm, state only")], "\u2013", "\u2013", "\u2013"],
  ]),
  new Paragraph({style: "Body", spacing: {after: 120}, children: []}),

  h1("VI", "Discussion"),
  body("The reproduction supports the central claim of [1]: on Push, exact goal relabelling gives almost the same speed-up as twice the real data. Our results show that this depends on the augmentation being exact. Relaxing dynamics invariance by a few millimetres, far below the 5 cm tolerance that defines success, is enough to remove the benefit, so the validity assumption of [1] is not a technicality but the condition under which its conclusions hold."),
  body("The analysis suggests why the margin is so small. Almost no rewards change, but every copy of a resting block shows motion that the real data never contains, so half of every batch contradicts the other half about what happens when the arm is elsewhere. The bimodal outcomes (Fig. 4) fit this picture: the error does not slow learning down evenly but decides whether a run escapes the sparse-reward plateau, so the share of runs that learn is a better summary than mean success."),
  body("For sim-to-real practice, the result gives a concrete standard. Synthetic data from an approximate simulator, a learned model or a video world model is not automatically useful because it looks plausible: in this task it needs physical errors below about 6% of the task tolerance, and it should be checked above all for objects that move when nothing touches them. A cheap physical rule can certify part of the data as exact, which is what the locality-consistency correction does. ", hint("One sentence on whether the correction recovered the benefit.")),
  body("Two scales could set the tolerance: the success tolerance \u03b4, which decides rewards, and the size of a typical push (about 1.5 cm per step here), which decides how clearly real pushes stand out from noise. Because the reward channel turned out to be negligible, the push scale may be the more relevant one; varying \u03b4 would separate the two."),

  h1("VII", "Limitations"),
  body("The study uses one task and one algorithm, with fewer seeds than [1] for most conditions; outcomes are bimodal, so means carry wide uncertainty, and \u03c3* is an interpolation between tested values. The error is Gaussian noise on the block position, not the structured error of a real simulator, learned model or video model, and all results are in simulation. The correction relies on hand-chosen thresholds that suit tabletop pushing and were checked only with random and scripted actions, not the trained agent\u2019s. Whether \u03c3*/\u03b4 transfers to other tasks or tolerances is untested. Several baseline runs were cut short by the 11-hour session limit, the values of [1] are read by eye from its figure, and the published code needed reconstructed library versions, which may differ from those the authors used."),

  h1("VIII", "Conclusion"),
  body("Corrado and Hanna [1] showed that dynamics-invariant augmentation can nearly match twice the real data, assuming every augmented transition is physically exact. We reproduced their PandaPush result and then relaxed that assumption: the benefit survives only position errors below about 0.28 cm, 6% of the success tolerance, and the error acts through the next state rather than the reward, by making untouched objects appear to move. A locality-consistency correction restores exact validity wherever a resting block is out of the gripper\u2019s reach. ", hint("Final sentence with the correction result and its implication."), " Synthetic robot data should be judged by its physical validity, not only by how plausible it looks."),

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
  ref(16, "C. Lu, P. J. Ball, Y. W. Teh, and J. Parker-Holder, “Synthetic experience replay,” in Adv. NeurIPS, 2023."),
  ref(17, "H. Lee, K. Lee, and S. Yang, “Curating synthetic robot data via replay consistency in learned dynamics,” arXiv:2612.08489, 2026."),
  ref(18, "S. Pitis, E. Creager, A. Mandlekar, and A. Garg, “MoCoDA: Model-based counterfactual data augmentation,” in Adv. NeurIPS, 2022."),
];

const page = {size: {width: 11906, height: 16838}, margin: {top: 1080, bottom: 1440, left: 900, right: 900}};
const doc = new Document({
  creator: "Marco", title: "When Augmented Data Is Only Approximately Valid (draft)",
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
