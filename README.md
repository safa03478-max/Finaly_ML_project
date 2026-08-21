# ML Studio Pro — Fixed Leak-Safe Version

مشروع Machine Learning عام يعمل مع datasets مختلفة من خلال **Streamlit GUI** + **Jupyter Notebooks**.

## أهم التعديلات في النسخة دي

- منع **Data Leakage** في التدريب والمقارنة والتuning.
- `train_test_split` يتم قبل أي imputation / encoding / scaling خاص بالموديل.
- Missing values في الـ **target** يتم حذف صفوفها فقط، ولا يتم عمل imputation للـtarget.
- الـnumeric missing values يتم التعامل معها داخل الـPipeline باستخدام median.
- الـcategorical missing values يتم التعامل معها داخل الـPipeline باستخدام most-frequent.
- الـcategorical features يتم One-Hot Encoding لها تلقائيًا داخل الـPipeline.
- Scaling يتم تلقائيًا للموديلات التي تحتاجه مثل Logistic Regression / SVM / KNN / MLP / SVR.
- Classification يستخدم stratified split متى كان ذلك ممكنًا.
- SMOTE / Random undersampling يتم تطبيقهما على **training data فقط** داخل الـPipeline.
- Compare All Models يستخدم **نفس train/test split** لكل الموديلات.
- Select Best Model يحتفظ بنفس الـholdout test set ولا يعمل split جديد.
- يمكن اختيار أفضل Classification model حسب F1 / Balanced Accuracy / Accuracy / Precision / Recall.
- إضافة Regression models: Decision Tree, Random Forest, KNN, SVR, Gradient Boosting بالإضافة إلى Linear Regression وXGBoost.
- GridSearchCV يشغّل الـpreprocessing داخل كل CV fold بطريقة leak-safe.
- إصلاح زر استخدام أفضل GridSearch model عن طريق حفظ النتيجة في `session_state`.
- إصلاح مشكلة إعادة تحميل الملف في Streamlit عند كل rerun باستخدام file signature.
- الـInference يدعم numeric + categorical inputs ويأخذ **raw values** مباشرة.
- الـmodel export أصبح `model_bundle.joblib` ويحتوي على preprocessing pipeline + model + target encoder + feature list.
- دعم `.xls` بإضافة `xlrd`.
- تحديث Notebooks 03/04/05 لتستخدم نفس التصميم الآمن.

## هيكل المشروع

```text
ML_Project/
├── README.md
├── requirements.txt
├── gui/
│   ├── app.py
│   └── requirements.txt
└── notebooks/
    ├── 01_File_Upload.ipynb
    ├── 02_Data_Visualization.ipynb
    ├── 03_Preprocessing.ipynb
    ├── 04_Model_Selection.ipynb
    └── 05_Model_Evaluation.ipynb
```

## تشغيل الـStreamlit على VS Code

من داخل فولدر `ML_Project`:

```bash
pip install -r requirements.txt
cd gui
python -m streamlit run app.py
```

أو لو أنتِ واقفة داخل `gui`:

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

المتصفح غالبًا هيفتح تلقائيًا على:

```text
http://localhost:8501
```

## الـGUI Flow

1. **Data**
   - Upload CSV / XLSX / XLS
   - Overview
   - Duplicates & Constants
   - Inconsistent Values
   - Invalid Values

2. **Visualization**
   - Univariate
   - Bivariate
   - Categorical
   - Correlation

3. **Preprocessing**
   - Encoding
   - Normalization
   - Missing Values
   - Outliers
   - Transformations
   - RFE / PCA
   - Imbalanced Data configuration

   > الـmanual preprocessing هنا مفيد للشرح/الاستكشاف/تصدير نسخة processed، لكن قسم Modeling يبدأ من cleaned modeling data ويعمل preprocessing الخاص بالموديل داخليًا على train فقط.

4. **Modeling**
   - Train a Model
   - Hyperparameter Tuning
   - Compare All Models
   - Select & Save Best
   - Model Evaluation
   - Inference

5. **Export**
   - Processed CSV / Excel
   - Complete `model_bundle.joblib`

## Classification Models

- Decision Tree
- Logistic Regression
- SVM
- Random Forest
- K-Nearest Neighbors
- Naive Bayes
- Neural Network (MLP)
- XGBoost (when installed)

## Regression Models

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- KNN Regressor
- SVR
- Gradient Boosting Regressor
- XGBoost Regressor (when installed)

## تشغيل الـNotebooks

```bash
cd notebooks
jupyter notebook
```

الترتيب المقترح:

1. `01_File_Upload.ipynb`
2. `02_Data_Visualization.ipynb`
3. `03_Preprocessing.ipynb`
4. `04_Model_Selection.ipynb`
5. `05_Model_Evaluation.ipynb`

Notebook 04 يحفظ:

```text
data/model_bundle.joblib
```

والـNotebook 05 يقيّمه باستخدام نفس الـholdout test set.
"# Finaly_ML_Project" 
