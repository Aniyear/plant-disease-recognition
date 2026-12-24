const { p, h1, h2, bullets, refs, figure, table, titleBlock, save, read } = require("./lib");
const e = read("results/eda.json"), b = read("results/baselines.json");
const pv = e.plantvillage, pd = e.plantdoc, g = e.groups;
const n = (x) => x.toLocaleString("en-US");
const pct = (x, d = 1) => (100 * x).toFixed(d) + "%";
const med = (d, k) => e.pixels[d][k]["0.5"].toFixed(2);
const shared = e.per_class.filter((r) => r.pd_train + r.pd_test > 0);
const testCounts = shared.map((r) => r.pd_test);
const crops = { "Corn_(maize)": "Corn", "Pepper,_bell": "Pepper", "Cherry_(including_sour)": "Cherry" };
const species = Object.keys(pv.species_counts).map((s) => {
  const c = e.per_class.filter((r) => r.name.startsWith((crops[s] || s) + ":"));
  return [crops[s] || s, c.length, n(pv.species_counts[s]), c.filter((r) => r.pd_train + r.pd_test > 0).length, n(pd.species_counts[s] || 0)];
});

save("02_data_and_eda.docx", "Plant Disease Recognition: Data and Exploratory Analysis", [
  titleBlock("CV 4. Computer Vision and Image Recognition · Final project, report 2",
    "Plant Disease Recognition from Leaf Images: Data and Exploratory Analysis",
    ["**Author:** Aniyar Baibossyn", "**Instructor:** Mansiya Kantureyeva", "Astana IT University, 25 December 2026"]),

  h1("1. Summary"),
  p("The project trains on laboratory photos (PlantVillage) and tests on photos from outside the laboratory (PlantDoc). The analysis of both datasets gave five findings that shape the experiment design:"),
  bullets([
    `**Leaves repeat.** PlantVillage has a median of ${g.photos_per_leaf["0.5"]} photos per leaf. In a random split ${pct(g.random_split_leak)} of test images share a leaf group with the training set, so the data are split by leaf.`,
    `**The background gives the class away.** A classifier that sees 8 border pixels reaches ${pct(b.eight_pixels.pv_test.acc)} on PlantVillage. Models are therefore also tested with the background or the leaf removed.`,
    `**Classes are imbalanced.** The largest PlantVillage class is ${pv.imbalance.toFixed(0)} times larger than the smallest, so macro-F1 is reported next to accuracy.`,
    `**The two domains differ** in resolution, saturation, contrast and background. This motivates strong augmentation and background replacement.`,
    `**PlantDoc is small and noisy.** The official test set has ${pd.split.test} images, ${Math.min(...testCounts)} to ${Math.max(...testCounts)} per class, so results per class on it are not reliable.`]),

  h1("2. Datasets"),
  table("The two datasets after preparation", ["Property", "PlantVillage [1]", "PlantDoc [2]"], [
    ["Role", "Training, validation, laboratory test", "Field test, few-shot fine-tuning"],
    ["Images used", n(pv.images), n(pd.images)],
    ["Classes / crops", `${pv.classes} / ${pv.species}`, `${pd.classes} / ${pd.species}`],
    ["Healthy images", `${n(pv.healthy_images)} (${pct(pv.healthy_images / pv.images, 0)})`, `${n(pd.healthy_images)} (${pct(pd.healthy_images / pd.images, 0)})`],
    ["Largest class", `${pv.largest[0]}, ${n(pv.largest[1])}`, `${pd.largest[0]}, ${n(pd.largest[1])}`],
    ["Smallest class", `${pv.smallest[0]}, ${n(pv.smallest[1])}`, `${pd.smallest[0]}, ${n(pd.smallest[1])}`],
    ["Largest / smallest", pv.imbalance.toFixed(1), pd.imbalance.toFixed(1)],
    ["Image size", "256×256, all images", `${n(pd.n_sizes)} different sizes, median short side ${pd.short_side["0.5"].toFixed(0)} px`],
    ["Capture", "Detached leaf on a plain background", "Photos collected from the web, mostly in the field"],
    ["Extra annotation", "Leaf identifiers, segmented copies", "None used"]], [24, 44, 44]),
  p("**Sources.** PlantVillage was taken from the authors' repository in its original form. The popular “augmented” copies were avoided on purpose, because transformed versions of one photo can end up in both train and test. PlantDoc was taken from its authors' repository, which states the CC BY 4.0 licence."),
  figure("lab_field_samples.png", "The same six classes in both domains. Field examples were chosen without watermarks.", 600,
    "Six leaf diseases shown as laboratory photos in the top row and field photos in the bottom row"),

  h1("3. Data preparation"),
  h2("3.1 Cleaning"),
  bullets([
    `**PlantDoc duplicates.** 11 training images are exact copies of test images, and 1 more is a duplicate inside the same part. All 12 were removed, leaving ${n(pd.split.train)} training and ${pd.split.test} test images.`,
    "**PlantDoc spider mites class.** It has 2 training images and no test images, so it was excluded.",
    `**PlantVillage duplicates.** ${pv.exact_duplicate_files} files repeat another file exactly. Every copy has the same label and lies in the same part of the split, so there is no leak and they were kept.`,
    "**File formats.** 11 PlantDoc images and 1 PlantVillage image are not plain RGB; all were converted. 87 PlantDoc files had names that Windows does not allow and were renamed.",
    "**Overlap between datasets.** No file occurs in both datasets (compared by MD5 hash; resized copies would not be found this way)."]),
  h2("3.2 Class mapping"),
  p(`Each PlantDoc class was matched by hand to a PlantVillage class. All ${pd.classes} remaining classes have a match, covering ${pd.species} of the ${pv.species} crops. PlantDoc names healthy classes only by crop, for example “Apple leaf”; they are treated as healthy, following the dataset's naming. The other ${pv.classes - pd.classes} PlantVillage classes have no field images, so the project says nothing about field accuracy on them.`),
  table("Classes and images per crop", ["Crop", "PlantVillage classes", "PlantVillage images", "Shared classes", "PlantDoc images"],
    species, [24, 22, 22, 20, 22], { right: [1, 2, 3, 4] }),
  h2("3.3 Leaf-grouped split"),
  p(`The authors of PlantVillage publish a file that links photos to leaves. It covers ${n(g.by_source.leaf_map)} images of ${n(g.leaves)} leaves. The median is ${g.photos_per_leaf["0.5"]} photos per leaf, the maximum is ${g.photos_per_leaf.max}. For the other ${n(g.by_source.camera_block)} images the leaf is unknown. They were grouped by class, photographer prefix and blocks of 20 consecutive camera numbers, because neighbouring shots usually show the same leaf.`),
  figure("eda_leaf_groups.png", `Photos per leaf for the ${n(g.leaves)} leaves in the authors' leaf map.`, 420,
    "Histogram of the number of photos per leaf with a strong peak at four"),
  p(`To see what a common random split would do, one was generated for comparison: **${pct(g.random_split_leak)}** of its test images share a group with a training image. For images whose leaf is known from the authors' file the share is ${pct(g.random_split_leak_leaf_map_only)}. Such a test partly measures memory of known leaves. The grouped split avoids this.`),
  table("Final split", ["Dataset", "Train", "Validation", "Test"], [
    ["PlantVillage, grouped by leaf", n(pv.split.train), n(pv.split.val), n(pv.split.test)],
    ["PlantDoc, official split", n(pd.split.train), "–", n(pd.split.test)]], [50, 20, 20, 20], { right: [1, 2, 3] }),
  p("The split is stratified: groups are distributed within every class, and each PlantVillage class has at least 108 training, 24 validation and 20 test images. The split files are stored in the project repository, so all experiments use the same images."),

  h1("4. Exploratory analysis"),
  h2("4.1 Class balance"),
  p(`Three classes (orange greening, tomato yellow leaf curl and healthy soybean) hold ${pct((5507 + e.per_class.find((r) => r.name === "Tomato: yellow leaf curl").train + e.per_class.find((r) => r.name === "Tomato: yellow leaf curl").val + e.per_class.find((r) => r.name === "Tomato: yellow leaf curl").test + 5090) / pv.images, 0)} of PlantVillage, and tomato alone accounts for ${pct(pv.tomato_share, 0)}. PlantDoc is much more even. The class proportions also differ between the domains: orange greening, the largest laboratory class, does not occur in PlantDoc at all. A model that learned the laboratory class frequencies will be biased in the field.`),
  figure("class_distribution.png", "Images per class. The two horizontal axes have different scales.", 500,
    "Bar charts of images per class for PlantVillage and PlantDoc"),
  h2("4.2 Image size"),
  p(`All PlantVillage images are 256×256. PlantDoc ranges from ${pd.short_side.min.toFixed(0)} to ${n(pd.short_side.max)} px on the short side, with a median aspect ratio of ${pd.aspect["0.5"].toFixed(2)}. All images are resized to 224×224 without cropping. This keeps the whole leaf visible but squeezes wide photos, and large photos lose fine detail such as small lesions.`),
  figure("eda_sizes.png", "Image sizes in PlantDoc compared with the single PlantVillage size.", 410,
    "Scatter plot of PlantDoc image width against height on log scales"),
  h2("4.3 Colour, contrast and background"),
  p(`Four simple statistics were computed for all ${n(e.pixels.sample.plantdoc)} PlantDoc images and a random PlantVillage sample of the same size. Border variation is the standard deviation of luminance in a 12-pixel frame around the image; it is low when the background is uniform.`),
  table("Median image statistics (scale 0 to 1)", ["Statistic", "PlantVillage", "PlantDoc"], [
    ["Brightness", med("plantvillage", "brightness"), med("plantdoc", "brightness")],
    ["Contrast", med("plantvillage", "contrast"), med("plantdoc", "contrast")],
    ["Saturation", med("plantvillage", "saturation"), med("plantdoc", "saturation")],
    ["Border variation", med("plantvillage", "border_std"), med("plantdoc", "border_std")]], [50, 25, 25], { right: [1, 2] }),
  figure("eda_pixels.png", "Distribution of the four statistics in both datasets.", 520,
    "Four histograms comparing brightness, contrast, saturation and border variation"),
  p(`Median brightness is almost equal, so a brightness correction alone cannot close the gap. Field photos are more saturated, have more contrast and a much busier border. PlantDoc brightness has a second peak: ${pct(e.pixels["share_brightness_above_0.7"].plantdoc, 0)} of its images have mean brightness above 0.7, against ${pct(e.pixels["share_brightness_above_0.7"].plantvillage)} in PlantVillage. The images from this peak that were viewed are mostly leaves cut out on a white background.`),
  figure("eda_mean_images.png", "Pixel-wise mean image of the PlantVillage sample and of PlantDoc.", 320,
    "Average PlantVillage image shows a clear leaf silhouette; average PlantDoc image is nearly uniform"),
  p(`The mean images show the same difference: PlantVillage has one centred leaf on a grey background, while PlantDoc has no fixed layout. By the supplied masks, the leaf covers a median of ${pct(e.leaf_area["0.5"], 0)} of a PlantVillage image, so about half of each image is background.`),
  h2("4.4 Does the background reveal the class?"),
  p(`Following Noyan et al. [3], a random forest was trained on only 8 pixels at the image border: four corners and four edge midpoints. It reaches **${pct(b.eight_pixels.pv_test.acc)}** accuracy and a macro-F1 of ${b.eight_pixels.pv_test.macro_f1.toFixed(2)} on the leaf-grouped PlantVillage test set. Always predicting the most frequent class gives ${pct(b.majority.pv_test.acc)}. Noyan et al. report 49.0% with 8 background pixels. The two numbers come from different splits and pixel positions, but lead to the same conclusion.`),
  p("Some border pixels can touch the leaf, so this is not a pure background test. Still, 8 pixels cannot describe a disease. The most likely explanation is that photos of one class were taken in the same session with the same background and light. High accuracy on PlantVillage alone is therefore weak evidence that a model recognises symptoms."),
  h2("4.5 Quality of PlantDoc"),
  p("Viewing samples of PlantDoc showed several kinds of problem. They were not counted, and the images were kept so that results stay comparable with other work:"),
  bullets([
    "stock photos with watermarks, and images with printed captions;",
    "photos of fruit or of a whole plant instead of a leaf;",
    "collages, including one that shows two different corn rusts side by side under a single label;",
    "studio photos on a white or black background, so “field” is only approximately true."]),

  h1("5. Consequences for the experiments"),
  table("From finding to decision", ["Finding", "Decision"], [
    ["Several photos per leaf", "Split by leaf; measure separately how much a random split inflates the score"],
    ["Class imbalance", "Report macro-F1 next to accuracy; stratified split"],
    ["8 pixels predict the class", "Test with background or leaf blacked out; Grad-CAM; random background replacement in training"],
    ["Different colour, contrast and scale", "Strong colour and geometric augmentation"],
    ["Only 236 field test images", `Models that never saw PlantDoc are tested on all ${n(pd.images)} images; confidence intervals for field results`],
    ["11 classes without field images", "Field results are limited to 27 classes, and this is stated with the results"]], [42, 70]),

  h1("6. Limitations"),
  bullets([
    "The camera-number grouping is a heuristic. For those images a leaf may still appear in two parts of the split.",
    "The class mapping relies on the names given by the dataset authors. No plant pathologist checked the labels.",
    "Near-duplicates (resized or cropped copies) were not searched for, only exact copies.",
    "PlantVillage pixel statistics come from a random sample, not from the full dataset."]),

  h1("References"),
  refs([
    "Hughes D. P., Salathé M. An open access repository of images on plant health to enable the development of mobile disease diagnostics. arXiv:1511.08060, 2015. Data: github.com/spMohanty/PlantVillage-Dataset.",
    "Singh D. et al. PlantDoc: a dataset for visual plant disease detection. CoDS-COMAD 2020, 249–253. doi:10.1145/3371158.3371196. Data: github.com/pratikkayal/PlantDoc-Dataset.",
    "Noyan M. A. et al. Uncovering bias in the PlantVillage dataset. arXiv:2206.04374, 2022."]),

  h1("Appendix. Images per class"),
  table("Number of images per class and split part", ["Class", "PV train", "PV val", "PV test", "PD train", "PD test"],
    e.per_class.map((r) => [r.name, n(r.train), n(r.val), n(r.test), r.pd_train || "–", r.pd_test || "–"]),
    [40, 14, 14, 14, 14, 14], { right: [1, 2, 3, 4, 5], size: 18 }),
  p("PV is PlantVillage, PD is PlantDoc. A dash means that the class has no images in PlantDoc."),
]);
