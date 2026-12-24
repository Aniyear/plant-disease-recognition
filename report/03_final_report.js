const { p, h1, h2, bullets, refs, figure, table, eq, M, titleBlock, save, read, summary } = require("./lib");
const { sub, sup, frac, sum, sqrt, subsup } = M;
const e = read("results/eda.json"), b = read("results/baselines.json"), a = read("results/analysis.json");
const dq = read("results/data_quality.json");
const cam = read("results/gradcam_focus.json"), lat = read("results/latency.json");

const S = summary();
const n = (x) => x.toLocaleString("en-US");
const f1 = (x) => (100 * x).toFixed(1);
const v = (run, m) => f1(S[run][m]);
const ms = (run, m) => (S[run][m + "_std"] == null ? v(run, m) : `${v(run, m)} ± ${f1(S[run][m + "_std"])}`);
const cmp = (x, y) => a.comparisons[`${x} -> ${y}`];
const sg = (x) => (x < 0 ? "−" : "+") + Math.abs(x).toFixed(1);
const ci = (c) => `[${c.ci.map((x) => sg(x)).join(", ")}]`;
const mean = (xs) => xs.reduce((s, x) => s + x, 0) / xs.length;
const camMean = (run) => mean([0, 1, 2].map((s) => cam[`${run}_s${s}`].cam_inside_leaf));
const co = a.comparisons.coarse, X = a.extras, fs_ = a.few_shot;
const ALL = "pd_all.acc", LAB = "pv_test.acc";
const bg = "ft_effb0_strong_bg", base = "ft_effb0";
const augTest = (100 * (S[bg]["pd_test.acc"] - S[base]["pd_test.acc"])).toFixed(1);
const gap = (run) => (100 * (S[run][LAB] - S[run][ALL])).toFixed(1);

save("03_final_report.docx", "Plant Disease Recognition from Leaf Images: Final Report", [
  titleBlock("CV 4. Computer Vision and Image Recognition · Final project report",
    "Plant Disease Recognition from Leaf Images: From Laboratory Accuracy to Field Photos",
    ["**Author:** Aniyar Baibossyn", "**Instructor:** Mansiya Kantureyeva", "Astana IT University, December 2026"]),

  h1("Abstract"),
  p(`Classifiers of plant diseases reach about 99% accuracy on the PlantVillage benchmark, whose photos show single leaves on a plain background. This project measures how much of that accuracy survives on PlantDoc, a set of photos collected from the web, and tests ways to reduce the loss. Under one protocol with a split by leaf, 51 neural network runs and classical baselines were compared. A fine-tuned EfficientNet-B0 reaches ${v(base, LAB)}% on laboratory photos and ${v(base, ALL)}% on ${n(2558)} field photos. No model trained only on laboratory photos exceeds ${v("ft_deit_s_strong_bg", ALL)}% in the field. Strong augmentation, a wider zoom range and random backgrounds together add ${cmp(base, bg).diff.toFixed(1)} percentage points without field labels. Labelled field photos bring a further gain: ${fs_.pv.n[1]} of them raise accuracy on the official PlantDoc test set from ${fs_.pv.acc[0].toFixed(1)}% to ${fs_.pv.acc[1].toFixed(1)}%, and all ${n(fs_.pv.n[4])} raise it to ${fs_.pv.acc[4].toFixed(1)}%, at the cost of laboratory accuracy. A high PlantVillage score is therefore not evidence that a model is ready for use in the field.`),

  h1("1. Introduction"),
  p("Pathogens and pests reduce the global yield of the five major food crops by an estimated 17% (potato) to 30% (rice) [1]. Many diseases show first on the leaves, so a phone photo could give an early signal when no agronomist is available."),
  p("On the standard benchmark, PlantVillage [2], the task looks solved. Mohanty et al. reported 99.35% accuracy in 2016 [3], but only 31.4% on images from online sources. Noyan et al. [4] showed that a classifier that sees 8 background pixels reaches 49.0% on PlantVillage. The benchmark therefore rewards more than the recognition of disease."),
  p("**Research question.** How well do models trained on laboratory leaf images generalise to field photos, and which techniques reduce the gap?"),
  bullets([
    "**H1.** On laboratory images, fine-tuned pretrained networks outperform a CNN trained from scratch, which outperforms linear models on hand-crafted features.",
    "**H2.** Every model trained only on laboratory images loses a large part of its accuracy on field photos.",
    "**H3.** Part of the laboratory accuracy comes from the background rather than from the leaf.",
    "**H4.** Strong augmentation, random background replacement and fine-tuning on a small number of field photos each reduce the gap."]),
  p("**What the project adds.** It compares linear models, CNNs and a vision transformer under one protocol without leaf leakage; separates the effect of random backgrounds from the effect of scale with a control experiment; and measures how many labelled field photos are needed, with and without laboratory pretraining."),

  h1("2. Related work"),
  p("**PlantVillage classifiers.** After Mohanty et al. [3], Ferentinos [6] and others reported near-perfect accuracy with CNNs. Barbedo [7] names image background and capture conditions among the main factors that limit such systems in practice."),
  p("**Field data.** Singh et al. [5] published PlantDoc and reported that training on it improves accuracy by up to 31%."),
  p("**Shortcuts and distribution shift.** Geirhos et al. [8] describe how networks use any cue that separates the training classes, even one unrelated to the task. Kumar et al. [15] show that full fine-tuning can be less accurate than a linear probe on shifted data, because it distorts the pretrained features. Both effects are examined here."),

  h1("3. Data"),
  p(`**PlantVillage** (laboratory, source domain) has ${n(e.plantvillage.images)} images of ${e.plantvillage.classes} classes and ${e.plantvillage.species} crops. **PlantDoc** (field, target domain) has ${n(e.plantdoc.images)} images after cleaning and covers ${e.plantdoc.classes} of the same classes. A separate report, Data and EDA, describes both in detail.`),
  figure("lab_field_samples.png", "The same six classes in both domains. Field examples were chosen without watermarks.", 600,
    "Six leaf diseases shown as laboratory photos in the top row and field photos in the bottom row"),
  table("Data split", ["Dataset", "Train", "Validation", "Test"], [
    ["PlantVillage, grouped by leaf", n(e.plantvillage.split.train), n(e.plantvillage.split.val), n(e.plantvillage.split.test)],
    ["PlantDoc, official split", n(e.plantdoc.split.train), "–", n(e.plantdoc.split.test)]], [50, 20, 20, 20], { right: [1, 2, 3] }),
  p("Four findings of the exploratory analysis shaped the experiments:"),
  bullets([
    `**Leaves repeat.** The median leaf appears in 4 photos. In a random split ${(100 * e.groups.random_split_leak).toFixed(0)}% of test images share a leaf group with the training set, so the split is made by leaf.`,
    `**The background gives the class away.** A random forest on 8 border pixels reaches ${f1(b.eight_pixels.pv_test.acc)}% on PlantVillage; always predicting the largest class gives ${f1(b.majority.pv_test.acc)}%.`,
    "**Classes are imbalanced.** The largest PlantVillage class is 36 times larger than the smallest, so macro-F1 is reported with accuracy.",
    "**PlantDoc is small and noisy.** It contains stock photos, collages and some studio shots, and its official test set has only 236 images."]),

  h1("4. Methods"),
  h2("4.1 Models"),
  table("Compared models", ["Model", "Parameters", "Why it is included"], [
    ["HOG [9] + HSV histogram (996 features), logistic regression or linear SVM", "38 × 997", "Lower bound: hand-crafted shape and colour features"],
    ["CNN from scratch, 3 / 4 / 5 blocks", "0.29 / 1.18 / 4.73 M", "Learned features without pretraining; effect of depth"],
    ["EfficientNet-B0 [10]", "4.06 M", "Main model: small enough for repeated runs on a 6 GB GPU"],
    ["ResNet-50 [11]", "23.59 M", "Second CNN architecture"],
    ["DeiT-S [12]", "21.68 M", "Vision transformer, close in size to ResNet-50"]], [42, 26, 48]),
  p("A block of the scratch CNN has two 3×3 convolutions with batch normalisation and ReLU, then max pooling; the width doubles from 32 channels per block. Global average pooling, dropout (0.3) and a linear layer follow. The other networks start from ImageNet weights. In a **linear probe** only the last layer is trained; in **fine-tuning** all layers are."),
  h2("4.2 Loss and optimisation"),
  p("The network outputs logits z, which the softmax turns into class probabilities p. The loss is cross-entropy with label smoothing [16], ε = 0.1:"),
  eq("L = − ", sum([sub("q", "c"), " log ", sub("p", "c")], "c=1", "K"), " ,   ", sub("p", "c"), " = ", frac(["exp(", sub("z", "c"), ")"], [sum(["exp(", sub("z", "k"), ")"], "k=1", "K")]), " ,   ", sub("q", "c"), " = (1 − ε)·1[c = y] + ", frac("ε", "K")),
  p("Differentiating through the softmax gives a simple gradient with respect to each logit:"),
  eq(frac("∂L", ["∂", sub("z", "c")]), " = ", sub("p", "c"), " − ", sub("q", "c")),
  p("A confident correct prediction therefore contributes almost nothing, and errors dominate the update. Since q for the true class is slightly below 1, the loss stops rewarding ever larger logits. Backpropagation carries this gradient to the weights, which are updated with AdamW [13]:"),
  eq(sub("θ", "t+1"), " = ", sub("θ", "t"), " − ", sub("η", "t"), " ( ", frac(sub("m̂", "t"), [sqrt(sub("v̂", "t")), " + δ"]), " + λ", sub("θ", "t"), " )"),
  p("Here m̂ and v̂ are bias-corrected running averages of the gradient and of its square, and δ is a small constant. Dividing by √v̂ gives every weight its own step size. The weight decay λ acts outside this ratio, so its strength does not depend on the gradient history. The learning rate η rises linearly for 5% of the steps and then follows a cosine curve [17]."),
  table("Training settings", ["Setting", "Value"], [
    ["Learning rate", "Fine-tuning: 5·10⁻⁴ (EfficientNet-B0), 2·10⁻⁴ (ResNet-50), 1·10⁻⁴ (DeiT-S). Linear probe: 3·10⁻³. Scratch CNN: 2·10⁻³. Fine-tuning on PlantDoc: 3·10⁻⁴"],
    ["Epochs", "4 with ImageNet weights, 8 from scratch, 20 on PlantDoc"],
    ["Batch size", "64 (32 on PlantDoc)"],
    ["Weight decay", "0.05; none for the linear probes"],
    ["Other", "Images of 224×224, mixed precision, gradient norm clipped at 5, model of the last epoch"]], [22, 90]),
  h2("4.3 Reducing the gap"),
  bullets([
    "**Basic augmentation** (reference): flips, rotation up to 10° and random crops.",
    "**Strong augmentation:** rotation up to 35°, closer crops, changes of brightness, contrast, saturation and tint, blur and random erasing [18].",
    "**Wide zoom (control):** strong augmentation that can also shrink the image up to 1.6 times instead of 1.1.",
    "**Random backgrounds:** wide zoom, and with probability 0.7 the background is replaced by synthetic colour noise b, using the leaf mask m supplied with PlantVillage:"]),
  eq("x′ = m ⊙ T(x) + (1 − m) ⊙ b"),
  p("T is the geometric transform. After replacement the background carries no information about the class, so using it no longer lowers the loss. Because this setting also changes the scale of the leaf, the wide zoom control is needed to separate the two effects."),
  figure("augmentation.png", "Two training leaves (rows) under three augmentation levels. The last level is drawn with background replacement always on.", 560,
    "Original leaf photos and examples of basic, strong, and strong plus background augmentation"),
  p("**Few-shot fine-tuning.** Training continues on 10, 25, 50 or 100% of the PlantDoc training images, starting either from the laboratory model with random backgrounds or from plain ImageNet weights."),
  h2("4.4 Evaluation"),
  p(`Models that never saw PlantDoc are tested on all ${n(2558)} PlantDoc images. Models fine-tuned on PlantDoc are tested on its ${236} official test images only. **The two field scores must not be mixed:** the official test images are easier (for example, ${v(bg, "pd_test.acc")}% against ${v(bg, ALL)}% for the same model). Predictions are made over all 38 classes unless stated otherwise.`),
  bullets([
    "**Metrics:** accuracy, top-3 accuracy and macro-F1, the unweighted mean of per-class F1 over the classes present in the test set.",
    "**Seeds:** the main EfficientNet-B0 settings and all few-shot settings use 3 seeds and are given as mean ± standard deviation. Other settings use 1 seed.",
    "**Comparisons:** for two models the difference in accuracy is averaged over seeds for each image, and a 95% interval comes from 2,000 bootstrap resamples of the images. The interval covers the choice of test images, not the variation between training runs, and is not corrected for multiple comparisons. Stored predictions are rounded to half precision, so a difference can deviate from the tables by up to 0.2 points.",
    "**Masked images:** laboratory test images are also classified with the background or the leaf blacked out.",
    "**Grad-CAM [14]:** the feature maps A of the last convolutional layer are weighted by their averaged gradients. The share of the map L inside the leaf mask measures where the network looks:"]),
  eq(subsup("α", "k", "c"), " = ", frac("1", "Z"), sum([sum([frac(["∂", sup("z", "c")], ["∂", subsup("A", "ij", "k")])], "j")], "i"), " ,   ", sup("L", "c"), " = ReLU( ", sum([subsup("α", "k", "c"), sup("A", "k")], "k"), " )"),
  p("Hyper-parameters were fixed in one configuration file before any test score was seen. The exception is the wide zoom control, added after a first training series (see Appendix A)."),

  h1("5. Results"),
  h2("5.1 Laboratory accuracy"),
  table("Models trained on PlantVillage with basic augmentation, accuracy in %", ["Model", "Lab", "Lab macro-F1", "Field (2,558)", "Gap, points"], [
    ["HOG + colour, linear SVM", f1(b.linsvm.pv_test.acc), f1(b.linsvm.pv_test.macro_f1), f1(b.linsvm.pd_all.acc), (100 * (b.linsvm.pv_test.acc - b.linsvm.pd_all.acc)).toFixed(1)],
    ["HOG + colour, logistic regression", f1(b.logreg.pv_test.acc), f1(b.logreg.pv_test.macro_f1), f1(b.logreg.pd_all.acc), (100 * (b.logreg.pv_test.acc - b.logreg.pd_all.acc)).toFixed(1)],
    ...[["scratch_d3", "CNN from scratch, 3 blocks"], ["scratch_d4", "CNN from scratch, 4 blocks"], ["scratch_d5", "CNN from scratch, 5 blocks"],
      ["probe_effb0", "EfficientNet-B0, linear probe"], ["probe_r50", "ResNet-50, linear probe"], [base, "EfficientNet-B0, fine-tuned (3 seeds)"],
      ["ft_r50", "ResNet-50, fine-tuned"], ["ft_deit_s", "DeiT-S, fine-tuned"]].map(([k, t]) => [t, ms(k, LAB), v(k, "pv_test.macro_f1"), ms(k, ALL), gap(k)])],
    [46, 18, 18, 20, 16], { right: [1, 2, 3, 4] }),
  p(`Linear models on hand-crafted features stay below 89%. Learned features close most of the remaining error, and depth helps the scratch CNN: ${v("scratch_d3", LAB)}, ${v("scratch_d4", LAB)} and ${v("scratch_d5", LAB)}% with 3, 4 and 5 blocks. Pretraining matters less in the laboratory than expected. The 5-block CNN from scratch trails EfficientNet-B0 by only ${(100 * (S[base][LAB] - S.scratch_d5[LAB])).toFixed(1)} points and is slightly ahead of ResNet-50, although it was trained for twice as many epochs. PlantVillage is close to its ceiling and no longer separates good models from each other.`),
  figure("curves.png", "Learning curves, seed 0. Training loss includes label smoothing, so it cannot reach zero, and it is higher when augmentation is stronger.", 520,
    "Training loss and validation accuracy by epoch for a scratch CNN and two EfficientNet-B0 settings"),

  h2("5.2 The gap between laboratory and field"),
  figure("lab_vs_field.png", "Accuracy of the same models on laboratory and field photos.", 520,
    "Dot plot: laboratory accuracy between 87 and 99 percent, field accuracy between 4 and 21 percent"),
  p(`Every model loses most of its accuracy. The smallest gap in the table is ${gap("probe_r50")} points. The order of models also changes: the scratch CNNs, nearly perfect in the laboratory, fall to ${v("scratch_d3", ALL)}–${v("scratch_d4", ALL)}% in the field, while pretrained networks keep ${v(base, ALL)}–${v("ft_r50", ALL)}%. The benefit of ImageNet features is thus almost invisible on PlantVillage and clear on field photos.`),
  p(`Fine-tuning does not beat the linear probe in the field. For EfficientNet-B0 it gains ${(100 * (S[base][LAB] - S.probe_effb0[LAB])).toFixed(1)} points in the laboratory but changes field accuracy by ${sg(cmp("probe_effb0", base).diff)} points, 95% interval ${ci(cmp("probe_effb0", base))}; for ResNet-50 the field difference is ${sg(cmp("probe_r50", "ft_r50").diff)} ${ci(cmp("probe_r50", "ft_r50"))}. This agrees with Kumar et al. [15], but the probes were run with one seed, so the evidence is weak.`),

  h2("5.3 What the models rely on"),
  figure("views.png", "Laboratory test images with the background or the leaf blacked out.", 520,
    "Dot plot of accuracy on complete, leaf-only and background-only images for nine models"),
  p(`If a model used only the leaf, removing the background would cost little. For the fine-tuned EfficientNet-B0 it costs ${(100 * (S[base][LAB] - S[base]["pv_test_leaf.acc"])).toFixed(0)} points (${v(base, LAB)} → ${ms(base, "pv_test_leaf.acc")}%, a large spread between seeds), and the 4-block scratch CNN falls to ${v("scratch_d4", "pv_test_leaf.acc")}%. After training with random backgrounds the loss is ${(100 * (S[bg][LAB] - S[bg]["pv_test_leaf.acc"])).toFixed(1)} points and stable (${ms(bg, "pv_test_leaf.acc")}%). A black background is itself unusual for the network, so the first drop overstates the use of the background. The fact that strong augmentation alone already raises the leaf-only score to ${ms("ft_effb0_strong", "pv_test_leaf.acc")}% points the same way.`),
  p(`Grad-CAM points in the same direction. On ${n(cam[base + "_s0"].n)} laboratory images the leaf covers ${f1(cam[base + "_s0"].leaf_area)}% of the area. The basic model places ${f1(camMean(base))}% of the map inside the leaf and the model with random backgrounds ${f1(camMean(bg))}% (means of 3 seeds; every seed of the second model is above every seed of the first).`),
  figure("gradcam.png", "Grad-CAM for the predicted class. Green titles are correct predictions, red are wrong. Images come from a fixed random order; one photo with a signature was skipped.", 610,
    "Two laboratory and four field images with heat maps of two models"),
  p("The examples also show a limit of this method: both models look at the leaf of cedar apple rust and still call it grape esca. Looking at the right place is necessary but not sufficient."),

  h2("5.4 Reducing the gap without field labels"),
  figure("remedies.png", "Field accuracy of models that saw only laboratory photos. Small dots are seeds, large dots are means. Orange marks random backgrounds.", 530,
    "Horizontal dot plot of field accuracy for eight training recipes"),
  table(`Change in field accuracy on ${n(2558)} images, percentage points`, ["Comparison", "Change", "95% interval", "Seeds"], [
    ["EfficientNet-B0: basic → strong augmentation", cmp(base, "ft_effb0_strong"), "3 / 3"],
    ["EfficientNet-B0: strong → strong with wide zoom", cmp("ft_effb0_strong", "ft_effb0_strong_zoom"), "3 / 3"],
    ["EfficientNet-B0: wide zoom → random backgrounds", cmp("ft_effb0_strong_zoom", bg), "3 / 3"],
    ["**EfficientNet-B0: basic → all three**", cmp(base, bg), "3 / 3"],
    ["ResNet-50: basic → all three", cmp("ft_r50", "ft_r50_strong_bg"), "1 / 1"],
    ["DeiT-S: basic → all three", cmp("ft_deit_s", "ft_deit_s_strong_bg"), "1 / 1"]].map(([t, c, s]) => [t, sg(c.diff), ci(c), s]),
    [60, 14, 22, 12], { right: [1, 2, 3] }),
  p(`Each step helps, and in each step all three seeds of the better setting are above all three seeds of the weaker one. The control was worth adding: without it, the ${(cmp("ft_effb0_strong", "ft_effb0_strong_zoom").diff + cmp("ft_effb0_strong_zoom", bg).diff).toFixed(1)} points between strong augmentation and random backgrounds would have been credited to the backgrounds, while ${cmp("ft_effb0_strong", "ft_effb0_strong_zoom").diff.toFixed(1)} of them come from the zoom range. The price in the laboratory is negligible for EfficientNet-B0 (${v(base, LAB)} → ${v(bg, LAB)}%).`),
  p(`Architecture matters less than the training recipe. With all three measures the networks reach ${v(bg, ALL)}% (EfficientNet-B0), ${v("ft_r50_strong_bg", ALL)}% (ResNet-50) and ${v("ft_deit_s_strong_bg", ALL)}% (DeiT-S). The transformer has the highest score, but its lead over the much smaller EfficientNet-B0 is ${cmp(bg, "ft_deit_s_strong_bg").diff.toFixed(1)} points ${ci(cmp(bg, "ft_deit_s_strong_bg"))} with a single seed. Even the best model is wrong on about 7 of 10 field photos.`),

  h2("5.5 Learning from a few field photos"),
  figure("few_shot.png", "Accuracy on the 236 official PlantDoc test images after fine-tuning on field photos; mean and standard deviation of 3 seeds.", 430,
    "Line chart: accuracy rises with the number of field images and is higher when starting from the laboratory model"),
  table("Effect of labelled field photos, EfficientNet-B0, accuracy in %", ["Field photos", "Start: laboratory model", "Start: ImageNet", "Difference [95% interval]", "Lab accuracy afterwards"], [
    ["0", `${fs_.pv.acc[0].toFixed(1)} ± ${fs_.pv.std[0].toFixed(1)}`, "–", "–", v(bg, LAB)],
    ...[10, 25, 50, 100].map((f, i) => {
      const c = cmp(`few_from_imagenet_f${f}`, `few_from_pv_f${f}`);
      return [n(fs_.pv.n[i + 1]), ms(`few_from_pv_f${f}`, "pd_test.acc"), ms(`few_from_imagenet_f${f}`, "pd_test.acc"), `${sg(c.diff)} ${ci(c)}`, v(`few_from_pv_f${f}`, LAB)];
    })], [16, 24, 20, 30, 24], { right: [0, 1, 2, 3, 4] }),
  p(`${fs_.pv.n[1]} field photos, about 9 per class, add ${cmp(bg, "few_from_pv_f10").diff.toFixed(1)} points ${ci(cmp(bg, "few_from_pv_f10"))} to the best laboratory-only setting. On the same 236 images all augmentation measures together add ${augTest} points. All ${n(fs_.pv.n[4])} photos add ${(fs_.pv.acc[4] - fs_.pv.acc[0]).toFixed(1)} points. Laboratory data remain useful. With ${fs_.pv.n[1]} field photos the laboratory start is ${cmp("few_from_imagenet_f10", "few_from_pv_f10").diff.toFixed(1)} points better than ImageNet, and it already exceeds what the ImageNet start reaches with ${fs_.pv.n[2]} photos. The advantage shrinks to ${cmp("few_from_imagenet_f100", "few_from_pv_f100").diff.toFixed(1)} points with all ${n(fs_.pv.n[4])}. After that, the right class is among the top 3 answers in ${v("few_from_pv_f100", "pd_test.top3")}% of cases.`),
  p(`The gain has a cost. Laboratory accuracy falls from ${v(bg, LAB)} to ${v("few_from_pv_f100", LAB)}%. The network forgets above all the 11 classes that PlantDoc does not contain: on them accuracy falls from ${f1(X["lab_acc_" + bg].lab_only_classes)} to ${f1(X.lab_acc_few_from_pv_f100.lab_only_classes)}%, on the 27 shared classes to ${f1(X.lab_acc_few_from_pv_f100.shared_classes)}%. Mixing laboratory and field photos in one training set is the obvious next step; it was not tested here.`),

  h2("5.6 Ablation and data leakage"),
  table("One change at a time against EfficientNet-B0 with basic augmentation, accuracy in %", ["Setting", "Seeds", "Lab", "Field (2,558)"], [
    [base, "Reference"], ["abl_noaug", "No augmentation"], ["abl_nosmooth", "No label smoothing"], ["abl_nowd", "No weight decay"], ["abl_sgd", "SGD with momentum instead of AdamW"],
    ["ft_effb0_randsplit", "Random split instead of split by leaf"]].map(([k, t]) => [t, S[k].seeds, ms(k, LAB), ms(k, ALL)]), [56, 14, 20, 20], { right: [1, 2, 3] }),
  p(`The three seeds of the reference range from ${Math.min(...cmp(base, bg).a_seeds).toFixed(1)} to ${Math.max(...cmp(base, bg).a_seeds).toFixed(1)}% in the field, so the single runs without label smoothing, without weight decay and with SGD cannot be distinguished from it. Training without augmentation gives a high laboratory score, ${v("abl_noaug", LAB)}%, and the lowest field score, ${v("abl_noaug", ALL)}%. A choice made on PlantVillage validation accuracy alone would have picked it over better settings.`),
  p(`**Random split.** It raises laboratory accuracy from ${v(base, LAB)} to ${v("ft_effb0_randsplit", LAB)}% for EfficientNet-B0 and from ${v("scratch_d4", LAB)} to ${v("scratch_d4_randsplit", LAB)}% for the 4-block CNN. The rise is small in points because accuracy is near its ceiling, but for EfficientNet-B0 it removes more than half of the errors (${(100 * (1 - S[base][LAB])).toFixed(1)} → ${(100 * (1 - S.ft_effb0_randsplit[LAB])).toFixed(1)}%). Field accuracy does not improve. These are single runs on different test images, so the numbers are indicative.`),

  h2("5.7 Error analysis"),
  p(`**In the laboratory** the remaining errors are between similar diseases of one crop: with basic augmentation (seed 0), ${a.confusions_lab.ft_effb0_s0[0].n} of ${a.confusions_lab.ft_effb0_s0[0].of} tomato yellow leaf curl images are called bacterial spot, and ${a.confusions_lab.ft_effb0_s0[1].n} of ${a.confusions_lab.ft_effb0_s0[1].of} spider mites images target spot.`),
  p("**In the field** the errors are of a different kind (Figure 9)."),
  bullets([
    `**The crop itself is missed.** The basic model names the right crop in ${f1(co[base].crop)}% of field photos and the best EfficientNet-B0 in ${f1(co[bg].crop)}%. When the crop is right, the class is right in ${f1(co[base].class_given_crop)} and ${f1(co[bg].class_given_crop)}% of cases.`,
    `**A few classes attract predictions.** Strawberry leaf scorch does not occur in PlantDoc, yet the basic model predicts it for ${f1(X[base].predicted_leaf_scorch)}% of field photos and the model with random backgrounds for ${f1(X[bg].predicted_leaf_scorch)}%. Tomato late blight also collects many errors.`,
    `**Restricting the answer to the 27 possible classes helps only a little:** ${v(bg, ALL)} → ${v(bg, "pd_all_27way.acc")}%.`,
    `**Healthy leaves look sick.** Recall is ${f1(X[bg].recall["Tomato: healthy"])}% for healthy tomato and ${f1(X[bg].recall["Peach: healthy"])}% for healthy peach, against ${f1(X[bg].recall["Tomato: late blight"])}% for tomato late blight, which is predicted too often. For the simpler question “healthy or diseased” this model is right in ${f1(co[bg].healthy_or_not)}% of cases; always answering “diseased” gives ${f1(co.always_diseased)}%.`,
    `**Similar corn diseases merge.** In seed 0, ${a.confusions_field[bg + "_s0"][1].n} of ${a.confusions_field[bg + "_s0"][1].of} common rust and ${a.confusions_field[bg + "_s0"][0].n} of ${a.confusions_field[bg + "_s0"][0].of} northern leaf blight photos are called gray leaf spot.`]),
  figure("confusion_field.png", "Field confusion matrix of EfficientNet-B0 with random backgrounds, seed 0, rows normalised. The last column collects predictions of the 11 classes that do not occur in PlantDoc.", 500,
    "Heat map of true against predicted classes on PlantDoc with strong columns for tomato late blight and lab-only classes"),
  p(`After fine-tuning on all field training photos the crop is right in ${f1(co.few_from_pv_f100.crop)}% of the 236 test images, and “healthy or diseased” in ${f1(co.few_from_pv_f100.healthy_or_not)}%.`),

  h2("5.8 Computational cost"),
  table("Cost of the networks", ["Model", "Parameters, M", "CPU time per image, ms", "Training time, min"], [
    ["scratch_d4", "scratch_d4", "CNN from scratch, 4 blocks"], ["effb0", base, "EfficientNet-B0"], ["r50", "ft_r50", "ResNet-50"], ["deit_s", "ft_deit_s", "DeiT-S"]]
    .map(([l, k, t]) => [t, lat[l].params_m.toFixed(1), lat[l].cpu_ms.toFixed(0), S[k].minutes.toFixed(1)]), [44, 22, 28, 22], { right: [1, 2, 3] }),
  p("CPU time is the median of 45 forward passes with one image on a Ryzen 7 5800H; training time is for basic augmentation on an RTX 3060 Laptop GPU. EfficientNet-B0 is about twice as fast as ResNet-50 at similar field accuracy, which makes it the reasonable choice for an application. A small Gradio demo in the repository returns the three most likely classes and a Grad-CAM map for an uploaded photo."),

  h1("6. Discussion"),
  table("Answers to the hypotheses", ["Hypothesis", "Verdict", "Evidence"], [
    ["H1. Pretrained > scratch > linear in the laboratory", "Mostly supported", `${v(base, LAB)}% > ${v("scratch_d4", LAB)}% > ${f1(b.logreg.pv_test.acc)}%, but the 5-block CNN (${v("scratch_d5", LAB)}%) is on a par with fine-tuned ResNet-50 (${v("ft_r50", LAB)}%)`],
    ["H2. Large loss in the field", "Supported", `Gap of ${gap("probe_r50")} to ${(100 * (S.scratch_d5[LAB] - S.scratch_d5[ALL])).toFixed(1)} points for all networks with basic augmentation`],
    ["H3. Part of the accuracy comes from the background", "Supported", `8 border pixels give ${f1(b.eight_pixels.pv_test.acc)}%; removing the background costs ${(100 * (S[base][LAB] - S[base]["pv_test_leaf.acc"])).toFixed(0)} points; Grad-CAM moves to the leaf after background training`],
    ["H4. Augmentation, backgrounds and field photos reduce the gap", "Supported", `${sg(cmp(base, "ft_effb0_strong").diff)} points (strong augmentation), ${sg(cmp("ft_effb0_strong_zoom", bg).diff)} (backgrounds), ${sg(cmp(bg, "few_from_pv_f10").diff)} on the official test set (${fs_.pv.n[1]} field photos)`]], [36, 18, 62]),
  p(`**The background explains only part of the gap.** Random backgrounds remove most of the dependence on it, since leaf-only accuracy rises to ${v(bg, "pv_test_leaf.acc")}%. Yet ${gap(bg)} points of the gap remain. The rest must come from differences that masks do not touch, such as light, scale, several leaves in one frame, stage of the disease, plant variety and label noise in PlantDoc. This project does not separate these factors.`),
  p("**Practical advice.** Report results on field photos next to PlantVillage results. Use random backgrounds, since they cost nothing at inference. Above all, spend effort on collecting a few hundred labelled photos under the real conditions of use: on the official test images about 9 photos per class added as much as all augmentation measures together, and more photos kept adding. An application should show several candidates and should not be used for treatment decisions at the accuracy reached here."),

  h1("7. Limitations"),
  bullets([
    "PlantDoc was collected from the web. It is not a controlled field survey, its labels were not checked by a plant pathologist, and it contains studio and stock photos.",
    "Few-shot results rest on 236 test images with 4 to 12 images per class, so results per class are not reported for them.",
    "ResNet-50, DeiT-S, the linear probes, the scratch CNNs and the ablation have one seed.",
    "Hyper-parameters were set once and not tuned per model. The comparison is between reasonable settings, not the best possible ones.",
    "For some PlantVillage images the leaf is unknown and was grouped by camera number, so a small leak may remain.",
    `PlantDoc contains ${dq.plantdoc.near_duplicates.pairs} pairs of near-identical photos, and ${dq.plantdoc.near_duplicates.pairs_with_different_labels} of these pairs carry two different labels, so part of the measured error is label noise. ${dq.plantdoc.near_duplicates.test_images_with_a_train_twin} test images have a near copy in the training part. Without them the accuracy of the three fine-tuned settings that were checked changes by less than half a point.`,
    "Field accuracy is unknown for the 11 classes that PlantDoc does not contain."]),

  h1("8. Conclusion"),
  p(`Models that recognise ${v(base, LAB)}% of laboratory leaf photos recognise ${v(base, ALL)}% of field photos. Part of the laboratory score comes from the background, and part of the loss can be recovered without new labels: stronger augmentation, wider zoom and random backgrounds raise field accuracy to ${v(bg, ALL)}%. Labelled field photos raise it further, and laboratory pretraining makes them more effective, especially when there are few. The natural continuation is joint training on laboratory and field photos to avoid forgetting, detection of the leaf before classification, and a test set photographed under controlled field conditions.`),

  h1("References"),
  refs([
    "Savary S. et al. The global burden of pathogens and pests on major food crops. Nature Ecology & Evolution, 3, 430–439, 2019.",
    "Hughes D. P., Salathé M. An open access repository of images on plant health to enable the development of mobile disease diagnostics. arXiv:1511.08060, 2015. Data: github.com/spMohanty/PlantVillage-Dataset.",
    "Mohanty S. P., Hughes D. P., Salathé M. Using deep learning for image-based plant disease detection. Frontiers in Plant Science, 7:1419, 2016.",
    "Noyan M. A. et al. Uncovering bias in the PlantVillage dataset. arXiv:2206.04374, 2022.",
    "Singh D. et al. PlantDoc: a dataset for visual plant disease detection. CoDS-COMAD 2020, 249–253. doi:10.1145/3371158.3371196. Data: github.com/pratikkayal/PlantDoc-Dataset.",
    "Ferentinos K. P. Deep learning models for plant disease detection and diagnosis. Computers and Electronics in Agriculture, 145, 311–318, 2018.",
    "Barbedo J. G. A. Factors influencing the use of deep learning for plant disease recognition. Biosystems Engineering, 172, 84–91, 2018.",
    "Geirhos R. et al. Shortcut learning in deep neural networks. Nature Machine Intelligence, 2, 665–673, 2020.",
    "Dalal N., Triggs B. Histograms of oriented gradients for human detection. CVPR 2005, vol. 1, 886–893.",
    "Tan M., Le Q. V. EfficientNet: rethinking model scaling for convolutional neural networks. arXiv:1905.11946, 2019.",
    "He K., Zhang X., Ren S., Sun J. Deep residual learning for image recognition. CVPR 2016, 770–778.",
    "Touvron H. et al. Training data-efficient image transformers & distillation through attention. arXiv:2012.12877, 2020.",
    "Loshchilov I., Hutter F. Decoupled weight decay regularization. arXiv:1711.05101, 2017.",
    "Selvaraju R. R. et al. Grad-CAM: visual explanations from deep networks via gradient-based localization. ICCV 2017, 618–626.",
    "Kumar A., Raghunathan A., Jones R., Ma T., Liang P. Fine-tuning can distort pretrained features and underperform out-of-distribution. ICLR 2022. arXiv:2202.10054.",
    "Szegedy C. et al. Rethinking the Inception architecture for computer vision. CVPR 2016, 2818–2826.",
    "Loshchilov I., Hutter F. SGDR: stochastic gradient descent with warm restarts. arXiv:1608.03983, 2016.",
    "Zhong Z. et al. Random erasing data augmentation. arXiv:1708.04896, 2017."]),

  h1("Appendix A. Reproducibility"),
  p("Code, split files, configurations and the metrics of every run are kept in one repository. The tables and result figures of this report are generated from these files. Main commands:"),
  bullets([
    "scripts/download_data.py and src/data/prepare.py: data, split files and image cache;",
    "src/baselines.py and src/train.py --all: baselines and the 51 runs listed in configs/experiments.yaml;",
    "src/eda.py, src/figures.py and src/explain.py: statistics, figures and Grad-CAM."]),
  p("**Corrected error.** A first series of 48 runs was discarded. A visual check of augmented images showed that a rotation combined with a single flip also sheared the leaf. After the transform was fixed and verified, all runs were repeated with the same hyper-parameters, and the wide zoom control was added. The metrics of the first series are kept in the repository for comparison and are not used in this report."),

  h1("Appendix B. All settings"),
  table("Accuracy in % of every training setting. Leaf only: laboratory test images with a black background", ["Setting", "Seeds", "Lab", "Leaf only", "Field, all 2,558", "Field, 236 test"],
    [["scratch_d3", "Scratch CNN, 3 blocks"], ["scratch_d4", "Scratch CNN, 4 blocks"], ["scratch_d5", "Scratch CNN, 5 blocks"], ["scratch_d4_randsplit", "Scratch CNN, 4 blocks, random split"],
      ["probe_effb0", "EfficientNet-B0, probe"], ["probe_r50", "ResNet-50, probe"], [base, "EfficientNet-B0"], ["ft_effb0_strong", "EfficientNet-B0, strong"], ["ft_effb0_strong_zoom", "EfficientNet-B0, strong, wide zoom"],
      [bg, "EfficientNet-B0, strong, backgrounds"], ["ft_effb0_randsplit", "EfficientNet-B0, random split"], ["abl_noaug", "EfficientNet-B0, no augmentation"], ["abl_nosmooth", "EfficientNet-B0, no label smoothing"],
      ["abl_nowd", "EfficientNet-B0, no weight decay"], ["abl_sgd", "EfficientNet-B0, SGD"], ["ft_r50", "ResNet-50"], ["ft_r50_strong_bg", "ResNet-50, strong, backgrounds"], ["ft_deit_s", "DeiT-S"], ["ft_deit_s_strong_bg", "DeiT-S, strong, backgrounds"],
      ...[10, 25, 50, 100].map((f) => [`few_from_pv_f${f}`, `${f}% of PlantDoc, from laboratory model`]), ...[10, 25, 50, 100].map((f) => [`few_from_imagenet_f${f}`, `${f}% of PlantDoc, from ImageNet`])]
      .map(([k, t]) => [t, S[k].seeds, ms(k, LAB), S[k]["pv_test_leaf.acc"] == null ? "–" : ms(k, "pv_test_leaf.acc"), S[k][ALL] == null ? "–" : ms(k, ALL), ms(k, "pd_test.acc")]),
    [46, 10, 18, 14, 20, 20], { right: [1, 2, 3, 4, 5], size: 18 }),
]);
