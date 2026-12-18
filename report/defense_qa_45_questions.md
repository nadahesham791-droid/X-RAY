# Individual Oral Defense Preparation Guide (45 Questions — English + Egyptian Arabic)
## AIE231: AI-Based Pneumonia Detection from Chest X-Ray Images

> **Rubric Warning (10% Defense + Individual Adjustment up to -50% of Team Mark):**
> Every team member must explain their own work package **in depth** AND explain **any other part of the pipeline** and the team's main results. All answers below match our exact codebase in `src/`.

---

## Section A — Problem Formulation, Metrics & Class Imbalance

### Q1. Why did you choose Macro-F1 and Pneumonia Recall instead of Accuracy?
- **English:** Our dataset is imbalanced (~74% PNEUMONIA vs ~26% NORMAL in training). A trivial Majority-Class Baseline predicting PNEUMONIA for every scan achieves ~74% accuracy and 100% Pneumonia Recall, yet 0% Specificity (every healthy child is misdiagnosed). Macro-F1 weights both classes equally so ignoring the minority NORMAL class is heavily penalized, while Pneumonia Recall guards against life-threatening False Negatives.
- **المصري:** الداتا عندنا مش متوازنة (حوالي 74% التهاب رئوي و26% سليم). لو عملنا موديل ساذج بيقول على كل الصور "مريض"، هياخد 74% Accuracy و100% Pneumonia Recall، بس هيغلط في كل الأطفال السليمة (Specificity = 0%)! علشان كده اخترنا **Macro-F1** كمقياس اختيار أساسي لأنه بيدي الفئتين وزن متساوي، ومعاه **Pneumonia Recall** عشان نتأكد إننا مش بنفوّت مرضى.
- **Code Ref:** `src/utils.py` (`compute_binary_metrics`, `optimize_threshold_on_validation`), `configs/base.yaml`.

### Q2. What is the difference between a False Negative and a False Positive in Pneumonia screening?
- **English:** Positive class = `PNEUMONIA (1)`, Negative class = `NORMAL (0)`. A False Negative (FN) classifies an infected patient as NORMAL (high clinical risk: delayed treatment). A False Positive (FP) flags a healthy patient as PNEUMONIA (triggers radiologist review and extra workload/anxiety, lower immediate mortality risk).
- **المصري:** الـ False Negative يعني طفل عنده التهاب رئوي والموديل قال عليه سليم — ودي أخطر غلطة طبياً لأنها بتأخر العلاج. الـ False Positive يعني طفل سليم والموديل اشتبه فيه — ودي أخف لأنها بتحوّله لدكتور أشعة يتأكد بس بتزود الضغط والقلق.
- **Code Ref:** `src/utils.py` (`confusion_matrix(y_true, y_pred, labels=[0, 1])`).

### Q3. Define Precision, Recall (Sensitivity), Specificity, and F1-score mathematically.
- **English:** $\text{Precision} = \frac{TP}{TP+FP}$, $\text{Recall (Sensitivity)} = \frac{TP}{TP+FN}$, $\text{Specificity} = \frac{TN}{TN+FP}$ (= Recall of class 0 `NORMAL`), $F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$. Macro-F1 averages $F_{1,\text{NORMAL}}$ and $F_{1,\text{PNEUMONIA}}$ equally.
- **المصري:** الـ Precision: من كل اللي الموديل قال عليهم مريض، كام منهم مريض فعلاً. الـ Recall (Sensitivity): من كل المرضى الحقيقيين، الموديل لقط كام واحد. الـ Specificity: من كل السليمين الحقيقيين، الموديل عرف كام واحد (هي نفسها Recall للفئة 0). الـ F1 هو المتوسط التوافقي بين Precision و Recall.

### Q4. Why not just use Pneumonia Recall = 1.0 as the single selection metric?
- **English:** Because predicting `1` for every input trivially achieves Recall = 1.0 with 0.0 Specificity. We must either maximize Macro-F1 or maximize Recall subject to a minimum Specificity constraint (`min_specificity_constraint: 0.70`) on the validation set.
- **المصري:** لأن أي موديل يقول "Pneumonia" على كل الصور هياخد Recall = 100% من غير ما يتعلم أي حاجة! علشان كده بنختار الموديل بـ Macro-F1 وبنضبط الـ Threshold على الـ Validation بشرط إن الـ Specificity متقلش عن 0.70.

### Q5. What is ROC-AUC and why did you also report PR-AUC?
- **English:** ROC plots True Positive Rate (Recall) vs False Positive Rate ($1 - \text{Specificity}$) across all thresholds; AUC measures threshold-independent ranking quality (0.5 = random, 1.0 = perfect). Precision-Recall AUC (PR-AUC) is additionally informative on imbalanced data because ROC can look optimistic when one class dominates.
- **المصري:** منحنى ROC بيرسم العلاقة بين الـ Recall والـ False Positive Rate عند كل قيم الـ Threshold، والمساحة تحته (AUC) بتقيس جودة ترتيب الموديل بغض النظر عن الـ Threshold. وزوّدنا PR-AUC لأنه بيكون أدق في كشف المشاكل لما الداتا تكون غير متوازنة.
- **Code Ref:** `src/evaluate.py` (`plot_roc_and_pr_curves`).

### Q6. Which class is the minority class in Chest X-Ray (Pneumonia), and how do Class Weights work?
- **English:** `NORMAL (0)` is the minority class (~26%), NOT Pneumonia (~74%)! Balanced weights use $w_c = \frac{N_{\text{train}}}{2 N_c}$, giving `NORMAL` weight ~1.9 and `PNEUMONIA` weight ~0.68. This multiplies the BCE loss contribution of NORMAL samples so the model stops lazily over-predicting PNEUMONIA, raising NORMAL Specificity.
- **المصري:** خدعة ناس كتير بتغلط فيها: الفئة الأقل عندنا هي **NORMAL (السليم)** مش Pneumonia! معادلة الـ Class Weights هي $N/(2 N_c)$، فبتدي السليم وزن أكبر (~1.9) والمريض وزن أقل (~0.68) جوه دالة الخسارة، فالموديل بيتعاقب أكتر لما يغلط في السليم وبيرفع الـ Specificity.
- **Code Ref:** `src/data.py` (`compute_training_class_weights`).

### Q7. Why is the Confusion Matrix better than a single scalar metric?
- **English:** A single number hides error asymmetry. A 2×2 confusion matrix directly shows exact counts of TP, TN, FP, and FN so clinicians and engineers see whether mistakes are dangerous missed cases (FN) or false alarms (FP).
- **المصري:** الرقم الواحد بيخبي نوع الغلط. الـ Confusion Matrix بتوريك بالظبط كام مريض فاتك (FN) وكام سليم ظلمته (FP).

---

## Section B — Data Engineering, Leakage Prevention & Preprocessing

### Q8. Why did you replace the official Kaggle validation split?
- **English:** The official Kaggle `val` directory contains only 16 images (8 NORMAL, 8 PNEUMONIA). A single misclassified image shifts accuracy by 6.25%, making EarlyStopping and hyperparameter selection pure noise. We pooled original `train + val` and created an 85/15 split while keeping the original `test` split strictly untouched.
- **المصري:** الـ Validation الرسمي في Kaggle فيه 16 صورة بس! يعني لو الموديل غلط في صورة واحدة الدقة تقع 6.25%، فمينفعش نعتمد عليه في اختيار الموديل. دمجنا `train + val` وقسمناهم 85/15، وسبنا الـ `test` الرسمي مقفول تماماً للآخر.
- **Code Ref:** `src/data.py` (`create_leak_free_splits`).

### Q9. What is Data Leakage, and what three kinds of leakage did you prevent?
- **English:** Data leakage occurs when information from validation or test data influences training or preprocessing, inflating performance artificially. We prevented: (1) **Patient-level leakage** via `StratifiedGroupKFold` grouped by parsed `patient_id`; (2) **Exact duplicate leakage** via MD5 hashing across dev/test; (3) **Fitting/selection leakage** by computing class weights on training labels only and selecting models/thresholds on validation only.
- **المصري:** الـ Data Leakage يعني إن الموديل يغش معلومات من الـ Val أو الـ Test وقت التدريب. منعنا 3 أنواع: (1) تقسيم على مستوى المريض (`patient_id`) عشان صور نفس الطفل متبقاش في Train و Val، (2) فحص وحذف الصور المكررة بـ MD5، (3) حساب الـ Class weights من Train بس وضبط الـ Threshold من Val بس من غير ما نلمس الـ Test.

### Q10. How did you extract `patient_id` without fabricating data?
- **English:** Kermany filenames follow regex patterns like `person100_bacteria_475.jpeg` (`patient_id = person100`) and `NORMAL2-IM-1427-0001.jpeg` (`patient_id = normal2-im-1427`). If a mirror strips filenames (e.g., Hugging Face Parquet), `parse_kermany_filename` returns `None`, falls back to perceptual `dhash` grouping, and explicitly logs the limitation.
- **المصري:** استخرجنا الـ `patient_id` بـ Regex من أسماء الملفات الأصلية بتاعة Kermany. ولو الداتاسيت متحمّلة من مصدر مسح الأسماء، الكود **مبيألفش** IDs — بيرجع `None` ويقسم بـ perceptual hash ويوثّق ده كـ Limitation بكل أمانة.
- **Code Ref:** `src/data.py` (`parse_kermany_filename`).

### Q11. Why do Custom CNN and VGG16 use different preprocessing?
- **English:** Custom CNN trains from scratch, so scaling RGB `[0, 255]` to `[0, 1]` keeps gradients well-scaled. VGG16 was pretrained on ImageNet with Caffe-style BGR channel order and channel mean subtraction `[103.939, 116.779, 123.68]` via `vgg16.preprocess_input`. Feeding `[0, 1]` to VGG16 or applying `preprocess_input` twice destroys the pretrained feature distribution.
- **المصري:** الـ Custom CNN بتدرب من الصفر فقسمنا على 255 عشان القيم تبقى بين 0 و1. أما VGG16 متدرب أصلاً على ImageNet بصيغة BGR ومطروح منه متوسط ألوان ImageNet عن طريق `preprocess_input`. لو بعتله قيم `[0,1]` أو طبّقت `preprocess_input` مرتين، الأوزان الجاهزة بتبوظ.
- **Code Ref:** `src/preprocessing.py` (`apply_model_preprocessing`).

### Q12. How do you guarantee zero preprocessing mismatch between training and inference?
- **English:** Both `build_tf_dataset` (training) and `preprocess_single_image` (used by `predict.py` and Streamlit) import the exact same `apply_model_preprocessing` function in `src/preprocessing.py`, verified numerically in `tests/test_inference.py`.
- **المصري:** التدريب والـ `predict.py` و Streamlit كلهم بينادوا على نفس الدالة في `src/preprocessing.py`، وعاملين Unit Test في `test_inference.py` يتأكد إن الأرقام متطابقة.

### Q13. Why did you disable vertical flip and default horizontal flip in X-ray augmentation?
- **English:** Vertical flips create anatomically impossible upside-down lungs. Horizontal flips invert the cardiac silhouette from left to right (situs inversus, extremely rare). Instead we use clinically realistic small rotation (±10.8°), zoom (±10%), translation (±5%), and mild brightness/contrast jitter, strictly on training data only.
- **المصري:** الـ Vertical flip بيقلب الرئة فوق تحت وده مستحيل طبياً. والـ Horizontal flip بيعكس مكان القلب من الشمال لليمين! فاستخدمنا بس دوران خفيف (±10°)، زوم خفيف (±10%)، إزاحة بسيطة، وتغيير إضاءة وتباين خفيف، وعلى داتا التدريب فقط.
- **Code Ref:** `src/augmentation.py`.

### Q14. Why must all images be decoded as 3-channel RGB when X-rays are grayscale?
- **English:** Our audit revealed mixed 1-channel (`L`) and 3-channel (`RGB`) JPEGs in the dataset. Furthermore, ImageNet-pretrained VGG16 requires an input tensor of shape `(224, 224, 3)`. Decoding uniformly with `channels=3` replicates grayscale across 3 channels cleanly and consistently.
- **المصري:** الداتاسيت نفسها فيها صور 1-channel وصور 3-channel، وكمان VGG16 لازم ياخد 3 قنوات `(224, 224, 3)` زي ما اتدرب على ImageNet. فحوّلنا الكل بشكل موحد لـ RGB.

---

## Section C — Neural Networks, CNN, VGG16, Transfer Learning & Parameters

### Q15. Why does Baseline 2 (64×64 MLP) have MORE parameters than Model A (224×224 CNN) yet perform worse?
- **English:** Flattening $64\times64\times3$ creates $12{,}288$ independent inputs; connecting to 128 units takes $12{,}288 \times 128 + 128 = 1{,}572{,}992$ weights (`1.57M` total) with no spatial weight sharing. Our 4-block CNN uses small $3\times3$ shared kernels + GAP, needing only `423,361` parameters (~3.7× fewer!) while exploiting local spatial correlation and translation equivariance.
- **المصري:** الـ MLP بيفرد الصورة 64×64 لـ 12,288 رقم مستقل فبياخد 1.57 مليون باراميتر ومبيفهمش العلاقات المكانية بين البكسلات المتجاورة. أما الـ CNN بيستخدم فلاتر صغيرة 3×3 مشتركة (weight sharing) + GAP، فبياخد 423 ألف باراميتر بس وبيفهم الأشكال والتغيّمات الرئوية أحسن بكتير.
- **Code Ref:** `src/baselines.py`, `src/models.py`.

### Q16. Explain how a 2D Convolution (`Conv2D`) works and give its parameter formula.
- **English:** A `Conv2D` layer slides $K$ learnable filters of shape $(F_h \times F_w \times C_{\text{in}})$ across spatial locations computing dot products plus a bias per filter. Formula: $(F_h \times F_w \times C_{\text{in}} + 1) \times \text{filters}$. Example in Model A Block 1: $(3 \times 3 \times 3 + 1) \times 32 = 896$.
- **المصري:** طبقة الـ Conv2D بتحرّك فلاتر صغيرة (3×3) على الصورة كلها وبتضرب القيم في أوزان الفلتر وتجمعهم مع Bias عشان تطلع Feature Maps (زي حواف أو نسيج). معادلة الباراميترز: $(F \times F \times C_{\text{in}} + 1) \times \text{filters}$.

### Q17. What is the difference between `padding="same"` and `padding="valid"`, and why use `3×3` kernels?
- **English:** `same` pads borders with zeros so spatial height/width stays constant after convolution (downsampling is controlled solely by MaxPooling). Two stacked `3×3` convs achieve a `5×5` receptive field with fewer parameters ($2 \times 9 = 18$ vs $25$) and an extra ReLU nonlinearity (the core VGG design principle).
- **المصري:** `padding="same"` بيحافظ على مقاس الصورة بعد الـ Conv وبيسيب تصغير المقاس لطبقة الـ MaxPooling بس. وفلتر 3×3 صغير وموفر في الباراميترز، وتكراره (زي في VGG16) بيديك مجال رؤية أوسع مع غير-خطية أكتر.

### Q18. What does `MaxPooling2D((2,2))` do, and how many parameters does it have?
- **English:** It takes the maximum activation inside each non-overlapping $2\times2$ window, halving height and width (`224 -> 112 -> 56 -> 28 -> 14`), reducing computation and adding slight local translation invariance. It has **0 learnable parameters**.
- **المصري:** بياخد أكبر قيمة في كل مربع 2×2، فبيصغّر الطول والعرض للنص وبيقلل الحسابات وبيدي ثبات بسيط ضد تحرك الشكل في الصورة، ومفيهوش أي باراميترز للتدريب (0 params).

### Q19. Why did you use `GlobalAveragePooling2D` (GAP) instead of `Flatten` after VGG16?
- **English:** VGG16's `block5_pool` outputs `(7, 7, 512)`. `Flatten` yields `25,088` features, so a `Dense(256)` layer would need `6.42M` weights (severe overfitting on ~4,400 training X-rays!). GAP averages each $7\times7$ map into 1 number -> `(512,)` features, so `Dense(256)` needs only `131,328` weights (~49× smaller head!).
- **المصري:** آخر طبقة في VGG16 بتطلع `(7, 7, 512)`. لو عملت Flatten هيطلع 25,088 رقم ولو وصلتهم بـ Dense(256) هتاخد 6.4 مليون باراميتر وهتعمل Overfitting فوري على 4400 صورة! الـ GAP بياخد متوسط كل خريطة فيطلع 512 رقم بس، فالـ Head كله يبقى 131 ألف باراميتر بس.

### Q20. How many parameters does `BatchNormalization` have, and why are half non-trainable?
- **English:** For $C$ channels, `BatchNormalization` has **$4C$ parameters**: $2C$ **trainable** ($\gamma$ scale, $\beta$ shift learned by backpropagation) and $2C$ **non-trainable** (exponential moving mean $\mu$ and variance $\sigma^2$ updated from batch statistics for inference). In Model A (`32+64+128+256 = 480` channels), BN adds $4 \times 480 = 1{,}920$ params (`960` trainable, `960` non-trainable).
- **المصري:** الـ BatchNorm فيها $4C$ باراميتر: $2C$ بيتدربوا بالـ backprop ($\gamma$ و $\beta$) و $2C$ مش بيتدربوا (المتوسط والتباين المتحركين اللي بيستخدمهم وقت الـ Inference). ده السبب إن Model A فيها 960 non-trainable parameters.
- **Code Ref:** `src/models.py` (`verify_hand_parameter_calculations`).

### Q21. Why ReLU in hidden layers and Sigmoid in the output layer?
- **English:** $\text{ReLU}(z)=\max(0,z)$ avoids saturation/vanishing gradients for positive activations and is fast to compute. For binary classification with 1 output neuron, $\text{Sigmoid}(z) = \frac{1}{1+e^{-z}} \in (0,1)$ produces a valid probability $P(\text{PNEUMONIA} \mid x)$ paired naturally with Binary Cross-Entropy loss.
- **المصري:** الـ ReLU بتمنع مشكلة تلاشي التدرج (Vanishing Gradient) في الطبقات العميقة وسريعة جداً. والـ Sigmoid في آخر نيورون بتحوّل الناتج لاحتمال بين 0 و1 يناسب التصنيف الثنائي مع Binary Cross-Entropy.

### Q22. Why use `he_normal` weight initialization with ReLU?
- **English:** Because ReLU zeroes out roughly half of negative pre-activations, He initialization scales initial weights by $\sqrt{2 / n_{\text{in}}}$ to preserve activation and gradient variance across deep layers, whereas Glorot/Xavier assumes symmetric linear/tanh activations.
- **المصري:** لأن ReLU بتصفّر نص القيم السالبة، التهيئة بطريقة He ($\sqrt{2/n_{\text{in}}}$) بتحافظ على ثبات تباين الإشارات والتدرجات عبر الطبقات العميقة وتمنع انفجارها أو تلاشيها في بداية التدريب.

### Q23. Explain Transfer Learning (Model B) vs Fine-Tuning (Model C).
- **English:** In Model B, all 13 VGG16 Conv2D layers (`14,714,688` params) are frozen as fixed ImageNet feature extractors and only the new head (`131,585` params) trains (`LR=5e-4`). In Model C, we load Model B's trained weights, keep early generic layers (`block1`–`block4`, `7,635,264` params) frozen, and unfreeze ONLY `block5` (`7,079,424` params) + head (`7,211,009` total trainable) with a tiny learning rate (`3e-5`).
- **المصري:** في Transfer Learning (Model B) بنجمّد كل طبقات VGG16 (14.7 مليون باراميتر) وندرب الـ Head الجديد بس (131 ألف). في Fine-Tuning (Model C) بنبدأ من أوزان Model B، نسيب أول 4 بلوكات متجمدين (لأنهم بيلقطوا حواف وأشكال عامة) ونفك تجميد **block5 بس** بـ Learning rate صغير جداً (`3e-5`) عشان يكيّف الملامح العميقة على شكل الرئة من غير ما يبوّظ الأوزان الأصلية.
- **Code Ref:** `src/models.py` (`build_vgg16_frozen`, `build_vgg16_finetuned`, `unfreeze_vgg16_last_block`).

### Q24. Why must we use a very small learning rate during Fine-Tuning (Model C)?
- **English:** A large learning rate causes large gradient updates that overwrite carefully learned ImageNet representations (catastrophic forgetting) and rapidly overfit our ~4,400 training scans. Starting from Model B's converged head ensures gradients entering `block5` are smooth and small.
- **المصري:** لو استخدمنا Learning rate كبير في الـ Fine-tuning، الخطوات الكبيرة هتدمّر الأوزان المتعلمة من ImageNet وتعمل Overfitting سريع. وكمان بدئنا من أوزان Model B عشان الـ Head يكون متدرب وميبعتش Gradients عشوائية ضخمة لـ block5.

### Q25. Why did you flatten the VGG16 Functional graph (`base_model.input -> base_model.output`)?
- **English:** Connecting directly to `base_model.output` exposes all 13 VGG16 Conv2D layers directly in `model.summary()` for exact hand-parameter auditing AND allows Grad-CAM (`model.get_layer("block5_conv3").output`) to backpropagate cleanly in Keras 3 without nested-graph disconnect errors.
- **المصري:** عشان `model.summary()` يعرض كل الـ 13 طبقة بتوع VGG16 بالتفصيل فنطابقهم مع الحساب اليدوي، وكمان عشان نعرف نسحب طبقة `block5_conv3` بسهولة لـ Grad-CAM من غير أخطاء Keras 3.

---

## Section D — Training, Backpropagation, Optimizers & Regularization

### Q26. Walk through how Backpropagation and your manual `tf.GradientTape` script work.
- **English:** Inside `with tf.GradientTape() as tape:`, TensorFlow records all forward operations on trainable variables (`y_pred = model(x, training=True)`) and computes scalar BCE loss. Calling `tape.gradient(loss, model.trainable_variables)` applies reverse-mode automatic differentiation (chain rule) from loss back to every kernel/bias. Finally, `optimizer.apply_gradients(zip(grads, vars))` updates weights in the negative gradient direction, strictly lowering batch loss.
- **المصري:** جوه `tf.GradientTape` التنسورفلو بيسجل كل العمليات اللي حصلت في الـ Forward Pass وحساب الـ Loss. لما بننادي `tape.gradient` بيطبق قاعدة السلسلة (Chain Rule) بالعكس فيحسب مشتقة الـ Loss بالنسبة لكل وزن، وبعدين `optimizer.apply_gradients` بيعدل الأوزان فـ الـ Loss بيقل فعلياً — وده أثبتناه بالأرقام والرسمة في `src/gradient_tape_demo.py`.
- **Code Ref:** `src/gradient_tape_demo.py`.

### Q27. Compare SGD, SGD with Momentum, and Adam.
- **English:** Vanilla SGD updates $\theta \leftarrow \theta - \eta g_t$, which oscillates in ravines and converges slowly. SGD + Momentum adds velocity $v_t = \beta v_{t-1} + g_t$ to dampen oscillations and accelerate along consistent directions. Adam maintains per-parameter moving averages of both the first moment (momentum $m_t$) and second moment (uncentered variance $v_t$, adaptive step sizes) with bias correction, giving fast stable convergence on CNNs.
- **المصري:** الـ SGD العادي بيمشي عكس التدرج خطوة ثابتة فبيكون بطيء وبيتهز. الـ SGD مع Momentum بيجمع سرعة من الخطوات اللي فاتت فيهدّي التذبذب ويسرّع الوصول. أما **Adam** فبيجمع بين الـ Momentum وضبط حجم الخطوة تلقائياً لكل باراميتر لوحده (Adaptive LR)، فبيكون أسرع وأكثر استقراراً في تدريب الـ CNN.
- **Code Ref:** `src/models.py` (`build_optimizer`).

### Q28. How does Dropout prevent Overfitting, and how does it behave at test time?
- **English:** During training, Dropout randomly zeroes a fraction $p$ (e.g. 0.4) of neurons each step and scales surviving activations by $\frac{1}{1-p}$ (inverted dropout), preventing co-adaptation of neurons (approximating an ensemble). At validation/test time (`training=False`), Dropout is turned OFF so all neurons participate deterministically.
- **المصري:** وقت التدريب الـ Dropout بيطفي نسبة عشوائية من النيورونات (مثلاً 40%) عشان الشبكة متعتمدش على مسار واحد وتحفظ الداتا. ووقت التقييم والاختبار بيتقفل خالص فكل الشبكة بتشتغل مع بعض.

### Q29. How do you diagnose Overfitting vs Underfitting from Learning Curves?
- **English:** **Overfitting:** training loss keeps dropping while validation loss flattens or rises (large train-val gap) -> fix with Dropout, Augmentation, EarlyStopping, smaller capacity, or more data. **Underfitting:** both training and validation loss stay high -> fix with higher capacity, better LR/optimizer, longer training, or unfreezing layers.
- **المصري:** الـ **Overfitting**: الـ train loss بيقل باستمرار لكن الـ val loss بيثبت أو يطلع لفوق (فجوة كبيرة بينهم). الـ **Underfitting**: الاتنين train و val loss عاليين والموديل مش قادر يتعلم الداتا أصلاً.

### Q30. Explain EarlyStopping and ReduceLROnPlateau.
- **English:** `EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)` stops training once validation loss fails to improve for 5 consecutive epochs and rolls back to the best validation weights. `ReduceLROnPlateau` halves the learning rate when `val_loss` stalls for 2 epochs to refine convergence into narrower minima.
- **المصري:** الـ EarlyStopping بيوقف التدريب لو الـ val_loss متحسنش 5 مرات ورا بعض وبيرجع لأحسن أوزان وصلها. و ReduceLROnPlateau بيقلل الـ Learning rate للنص لما الـ val_loss يثبت عشان الموديل يستقر في نقطة أقل.
- **Code Ref:** `src/train.py`.

### Q31. Why did you enable Mixed Precision (`mixed_float16`) on Colab T4, and why keep the final Dense layer `float32`?
- **English:** NVIDIA T4 Tensor Cores accelerate FP16 matrix multiplies ~1.5–2× and halve activation memory, keeping every run well under the 30-minute course ceiling. The final sigmoid output stays `dtype="float32"` to prevent numerical overflow/underflow in `log(p)` inside Binary Cross-Entropy.
- **المصري:** كارت Colab T4 فيه Tensor Cores بتسرّع حسابات `float16` للضعف تقريباً فبتضمن كل تجربة تخلص في أقل من 30 دقيقة. بس بنسيب آخر طبقة Sigmoid بصيغة `float32` عشان نمنع أخطاء الدقة الرقمية في حساب اللوغاريتم بتاع الـ Cross-Entropy.
- **Code Ref:** `src/utils.py` (`configure_runtime`), `src/models.py`.

---

## Section E — Experimentation, Ablations, Seeds & Evaluation

### Q32. What is One-Factor-at-a-Time tuning and why is it mandatory?
- **English:** Starting from a fixed reference configuration, we vary exactly ONE hyperparameter (e.g., LR alone, then Batch Size alone, then Optimizer alone, then filter width alone) while keeping everything else identical. Changing multiple factors simultaneously makes it impossible to attribute performance changes causally.
- **المصري:** يعني نثبّت كل الإعدادات ونغيّر عامل واحد بس في كل تجربة (مرة LR بس، مرة Batch Size بس، مرة Optimizer بس) عشان نعرف بدليل قاطع إيه اللي حسّن أو بوظ الأداء.
- **Code Ref:** `configs/experiments.yaml`, `src/experiment_runner.py`.

### Q33. What is an Ablation Study, and what were your four mandatory ablations?
- **English:** An ablation isolates the contribution of a single component by turning it ON vs OFF with everything else fixed. Our 4 ablations: (1) Dropout ON vs OFF, (2) Augmentation ON vs OFF, (3) Class Weights ON vs OFF, (4) Frozen VGG16 vs Fine-Tuned VGG16 (`block5`).
- **المصري:** الـ Ablation يعني تشيل أو تشغّل مكون واحد بس وتقيس أثره الحقيقي مع تثبيت الباقي: (1) Dropout، (2) Augmentation، (3) Class Weights، (4) تجميد VGG16 قصاد Fine-Tuning.

### Q34. Why train the final configuration with 3 Random Seeds and report `mean ± std`?
- **English:** Weight initialization, mini-batch shuffling, and random augmentation introduce run-to-run variance. Reporting a single lucky run can misrepresent true performance; 3 seeds quantify reproducibility and stability (`mean ± std`).
- **المصري:** التهيئة العشوائية للأوزان وترتيب الـ Batches بيخلوا كل رنّة تفرق شوية. لما ندرب على 3 Seeds ونكتب المتوسط ± الانحراف المعياري بنثبت إن النتيجة حقيقية ومستقرة مش ضربة حظ.
- **Code Ref:** `src/experiment_runner.py` (`run_final_three_seeds`).

### Q35. Why must the Test Set be touched ONLY ONCE at the very end?
- **English:** Repeatedly tuning hyperparameters, thresholds, or architectures using Test Set scores causes implicit overfitting to the Test Set, destroying its ability to estimate unseen generalization. All selection decisions used Validation exclusively.
- **المصري:** لو قعدت تجرب وتختار أحسن موديل أو Threshold على الـ Test Set، فأنت فعلياً بتعمل Overfitting على الـ Test وبتفقد المقياس الحقيقي لأداء الموديل على داتا جديدة.

### Q36. How did you optimize the decision threshold without leaking the Test Set?
- **English:** `optimize_threshold_on_validation` sweeps candidate thresholds from `0.10` to `0.90` on Validation probabilities ONLY, maximizing Macro-F1 subject to `Specificity >= 0.70`, saves the chosen scalar in `model_metadata.json`, and applies it unchanged to the Test Set.
- **المصري:** جرّبنا قيم الـ Threshold من 0.10 لـ 0.90 على الـ **Validation Set فقط** واخترنا القيمة اللي بتعظّم Macro-F1 بشرط Specificity ≥ 0.70، وبعدها طبقناها زي ما هي على الـ Test Set.
- **Code Ref:** `src/utils.py` (`optimize_threshold_on_validation`).

---

## Section F — Error Analysis, Grad-CAM, Deployment & Ethics

### Q37. How does Grad-CAM work, and why is it valuable for medical X-rays?
- **English:** Grad-CAM computes gradients of the predicted PNEUMONIA score w.r.t. the final Conv2D feature maps (`block5_conv3`), global-average-pools those gradients into channel importance weights, computes a ReLU-filtered weighted sum of feature maps, and upsamples it onto the X-ray. It reveals whether the CNN attends to true lung opacities or spurious shortcuts (borders, text markers).
- **المصري:** الـ Grad-CAM بياخد مشتقة توقع الموديل بالنسبة لآخر طبقة Conv2D عشان يعرف أنهي مناطق في الصورة أثّرت أكتر في القرار ويرسمها كـ Heatmap على الأشعة — فبنكتشف هل الموديل بيبص على الرئة فعلاً ولا بيغش من كتابة أو حواف الصورة!
- **Code Ref:** `src/error_analysis.py` (`compute_gradcam_heatmap`).

### Q38. Why did you break down errors by Bacterial vs Viral Pneumonia subtypes?
- **English:** Although our task is binary screening, original Kermany filenames distinguish bacterial vs viral pneumonia. Bacterial pneumonia typically shows dense focal lobar consolidation, whereas viral pneumonia produces subtler diffuse interstitial patterns—often causing higher False Negative rates!
- **المصري:** رغم إن التصنيف ثنائي، أسماء الملفات الأصلية بتقول الالتهاب بكتيري ولا فيروسي. البكتيري بيبان كبقعة واضحة، إنما الفيروسي بيكون منتشر وخفيف فأصعب على الموديل وغالباً نسبة الغلط فيه أعلى.
- **Code Ref:** `src/error_analysis.py` (`subtype_breakdown`).

### Q39. Why can there be a gap between Validation performance and Test performance on Kermany Chest X-Ray?
- **English:** The official 624-image Kermany test split exhibits known acquisition/distribution shift relative to the training split (different class ratio 62.5%/37.5%, different contrast/patient mix). Reporting this gap honestly and inspecting the misclassified cases via Grad-CAM demonstrates rigorous scientific evaluation.
- **المصري:** تقسيمة الـ Test الرسمية (624 صورة) في Kermany معروف إن فيها شوية اختلاف في التوزيع وجودة التصوير عن الـ Train، فممكن تلاقي أداء الـ Val أعلى شوية من الـ Test — وده مش عيب نخبيه، ده اكتشاف علمي بنشرحه بصراحة.

### Q40. How does your TFLite optimization bonus work?
- **English:** Using `tf.lite.TFLiteConverter.from_keras_model` with `Optimize.DEFAULT` (FP16 and Dynamic-Range Int8 weight quantization), we shrink weight storage from 32-bit floats to 16-bit/8-bit, measuring exact disk size reduction (MB), single-image latency (ms), and held-out Test Macro-F1 preservation.
- **المصري:** بنحوّل الموديل النهائي لـ TFLite مع تقليل دقة تخزين الأوزان (Quantization لـ FP16 و Int8)، فحجم الموديل بيقل للنص أو الربع مع قياس السرعة والـ Macro-F1 قبل وبعد.
- **Code Ref:** `src/evaluate.py` (`benchmark_tflite_optimization`).

### Q41. What happens if a user uploads a corrupted or non-image file to `predict.py` or Streamlit?
- **English:** `preprocess_single_image` validates the file via Pillow `Image.open().load()`, catches `UnidentifiedImageError`/`OSError`, and raises a clean `ValueError` caught gracefully by Streamlit's error banner (`st.error`) instead of crashing the app.
- **المصري:** دالة `preprocess_single_image` بتفحص الملف الأول وتطلع `ValueError` واضح، وStreamlit بيعرض رسالة خطأ محترمة للمستخدم من غير ما التطبيق يقع.
- **Code Ref:** `src/preprocessing.py`, `app/streamlit_app.py`, `tests/test_inference.py`.

### Q42. Why is your Streamlit app showing a real Failure Case?
- **English:** Both clinical transparency and the AIE231 rubric require showing where the model fails, not cherry-picking only successes. `src/error_analysis.py` exports a genuine misclassified held-out test X-ray + failure category into `models/metadata/demo_samples/` for interactive live inspection.
- **المصري:** عشان الشفافية العلمية وكمان شرط أساسي في الـ Rubric إن الديمو يشتغل على صورة جديدة ويعرض حالة فشل حقيقية ويشرح سبب الغلط.

### Q43. What are the biggest clinical and ethical limitations of your system?
- **English:** (1) Single-center pediatric cohort (ages 1–5, Guangzhou) — invalid on adults or external hospitals; (2) No clinical validation or regulatory clearance (FDA/CE); (3) Binary labels collapse severity and co-existing conditions; (4) Potential shortcut bias from X-ray borders/markers.
- **المصري:** (1) الداتا لأطفال من سنة لـ 5 سنين من مستشفى واحد في الصين فمتنفعش للبالغين، (2) مش معتمد طبياً ولا بديل لدكتور الأشعة، (3) التصنيف ثنائي مبيحددش شدة الحالة ولا أمراض تانية، (4) احتمالية تحيز لحواف أو علامات أجهزة الأشعة.

### Q44. How is your GitHub repository structured to guarantee reproducibility?
- **English:** Modular `src/` modules imported by thin notebooks, YAML experiment configs in `configs/`, deterministic seeds (`set_global_seed`), pinned `requirements.txt`, saved split manifests in `data/manifests/`, automated CI tests in `.github/workflows/ci.yml`, feature branches with peer-reviewed PRs, and final submission tag `v1.0`.
- **المصري:** الكود مقسّم Modular في `src/` ومفيش Notebook واحد ضخم، الإعدادات في `configs/`، Seeds ثابتة، إصدارات مكتبات مثبتة في `requirements.txt`، اختبارات أوتوماتيك بـ GitHub Actions، شغل على Feature Branches مع Code Review، وتاج نهائي `v1.0`.

### Q45. If the professor asks you about a part owned by another teammate, how do you answer?
- **English:** Every member must know the full end-to-end flow: `download_dataset.py` -> `data.py` (85/15 `patient_id` split) -> `preprocessing.py` (CNN `[0,1]` vs VGG16 `preprocess_input`) -> `baselines.py` (Majority & 64×64 MLP) -> `models.py` (A: 423K, B: 14.85M/131.6K trainable, C: 7.21M trainable) -> `experiment_runner.py` (Tuning, 4 Ablations, 3 Seeds) -> `evaluate.py` & `error_analysis.py` (Test + 20 Grad-CAM errors) -> `predict.py` & `streamlit_app.py`.
- **المصري:** لازم تبقى حافظ خريطة المشروع كلها من أول سطر لآخر سطر: تحميل الداتا وتقسيمها بالـ `patient_id` ← الـ Preprocessing والـ Augmentation ← الـ 2 Baselines ← الـ 3 موديلات وعدد الباراميترز اليدوي ← الـ Tuning والـ 4 Ablations والـ GradientTape والـ 3 Seeds ← التقييم مرة واحدة على الـ Test وتحليل 20 خطأ بـ Grad-CAM ← الـ Inference و Streamlit.
