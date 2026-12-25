"""Robustness checks for Stage 4. Run after clean.py and analyze.py, from the repository's top folder.
Writes outputs/robustness.json. Checks: (1) Holm correction, (2) permutation test and bootstrap interval for the
final model, (3) three-question model for SafeWeek, (4) sensitivity to how range answers are converted, (5) cluster stability."""
import json, re, warnings, numpy as np, pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, roc_auc_score
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_validate, permutation_test_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore')
SEED = 42
d = pd.read_csv('outputs/survey_clean.csv'); raw = pd.read_csv('data/raw/survey_raw.csv')
R0 = json.load(open('outputs/results.json')); OUT = {}
CAT = ['food', 'housing', 'transport', 'entertainment', 'shopping', 'education']
FEAT = ['unplanned_ord', 'first_half_ord', 's2i_w', 'tracking_ord', 'budget_ord', 'income_ord',
        'food_share', 'entertainment_share', 'shopping_share', 'dorm', 'first_year', 'family_src']
THREE = ['unplanned_ord', 'first_half_ord', 'food_share']

def model_data(df):
    df = df.copy()
    df['s2i_w'] = df.spend_to_income.clip(upper=df.spend_to_income.quantile(.95))
    df['budget_ord'] = df.budget.map({'No': 0, 'Mental': 1, 'Written': 2})
    df['dorm'] = (df.living == 'Dormitory').astype(int); df['first_year'] = (df.year == '1st year').astype(int)
    df['family_src'] = (df.source == 'Family support').astype(int)
    M = df[df.target.notna()].copy()
    for f in FEAT: M[f] = M[f].fillna(M[f].median())
    return M
inner = StratifiedKFold(4, shuffle=True, random_state=0)
def rf_grid(): return GridSearchCV(RandomForestClassifier(random_state=SEED, class_weight='balanced'),
        {'n_estimators': [150], 'max_depth': [3, 5], 'min_samples_leaf': [2, 4]}, cv=inner, scoring='f1')
def lr_grid(): return GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced')),
        {'logisticregression__C': [0.03, 0.1, 0.3, 1, 3]}, cv=inner, scoring='f1')
outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
def score(model, X, y):
    s = cross_validate(model, X, y, cv=outer, scoring=['accuracy', 'precision', 'recall', 'f1', 'roc_auc'], n_jobs=-1)
    return {k[5:]: float(np.mean(v)) for k, v in s.items() if k.startswith('test_')}

# 1. Holm correction over the eight group comparisons
t = sorted(R0['tests'], key=lambda x: x['p']); run = 0; holm = {}
for i, x in enumerate(t):
    run = max(run, min(1, x['p'] * (len(t) - i))); holm[x['label']] = run
OUT['holm'] = holm
# same correction with the two ordinal trend tests added (ten tests)
ten = {x['label']: x['p'] for x in R0['tests']}
ten['Trend: unplanned purchases'] = R0['spearman_unplanned'][1]; ten['Trend: early-month spending'] = R0['spearman_firsthalf'][1]
run = 0; OUT['holm_with_trends'] = {}
for i, (k, v) in enumerate(sorted(ten.items(), key=lambda x: x[1])):
    run = max(run, min(1, v * (len(ten) - i))); OUT['holm_with_trends'][k] = run

# 2. final model: permutation test (tuned settings fixed) and bootstrap interval of pooled out-of-fold AUC
M = model_data(d); y = M.target.astype(int).values; X = M[FEAT].values
rf = RandomForestClassifier(n_estimators=150, max_depth=3, min_samples_leaf=2, class_weight='balanced', random_state=SEED)
s, perm, p = permutation_test_score(rf, X, y, scoring='roc_auc', cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                                    n_permutations=500, random_state=SEED, n_jobs=-1)
OUT['permutation'] = dict(auc=s, null_mean=perm.mean(), null_95=np.quantile(perm, .95), p=p, n=500)
oof = np.zeros(len(y))
for tr, te in outer.split(X, y): oof[te] += rf.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1] / 5
rng = np.random.default_rng(SEED); bs = []
while len(bs) < 5000:
    i = rng.integers(0, len(y), len(y))
    if 0 < y[i].sum() < len(y): bs.append(roc_auc_score(y[i], oof[i]))
OUT['bootstrap_auc'] = dict(auc=roc_auc_score(y, oof), lo=np.quantile(bs, .025), hi=np.quantile(bs, .975))

# 3. three-question model
OUT['three_question'] = {'Random Forest': score(rf_grid(), M[THREE].values, y), 'Logistic Regression': score(lr_grid(), M[THREE].values, y)}

# stricter version: the three questions are re-chosen inside every training fold, so test folds never influence the choice
sel = make_pipeline(SelectKBest(f_classif, k=3), RandomForestClassifier(n_estimators=150, max_depth=3, min_samples_leaf=2, class_weight='balanced', random_state=SEED))
OUT['three_question_selected_in_fold'] = score(sel, X, y)
picks = pd.Series([f for tr, _ in outer.split(X, y) for f in np.array(FEAT)[SelectKBest(f_classif, k=3).fit(X[tr], y[tr]).get_support()]])
OUT['picked_in_folds_of_25'] = picks.value_counts().to_dict()

# 4. sensitivity: place every range answer low / mid / high inside its bracket
def convert(f):
    e = d.copy()
    for k, col in zip(CAT, raw.columns[7:13]):
        for i, v in raw[col].items():
            s = str(v).lower().replace('sum', '').strip()
            m = re.fullmatch(r'under ([\d,\s]+)', s); g = re.fullmatch(r'([\d,\s]+)-\s*([\d,\s]+)', s)
            num = lambda q: float(re.sub(r'\D', '', q))
            if m: e.loc[i, k] = f * num(m.group(1))
            elif g and num(g.group(2)) >= 10_000: e.loc[i, k] = num(g.group(1)) + f * (num(g.group(2)) - num(g.group(1)))
    e['total_spend'] = e[CAT].sum(axis=1).where(e[CAT].notna().sum(axis=1) >= 5)
    for k in CAT: e[f'{k}_share'] = e[k] / e.total_spend
    e['spend_to_income'] = e.total_spend / e.income_mid
    return e
def clusters(e):
    q = e[e.total_spend.notna()]; X = StandardScaler().fit_transform(q[[f'{k}_share' for k in CAT]])
    return q, X, KMeans(3, n_init=50, random_state=SEED).fit_predict(X)
_, X0, base = clusters(d); OUT['sensitivity'] = {}
for f in (0.25, 0.5, 0.75):
    e = convert(f); q, _, lab = clusters(e); Me = model_data(e)
    g = q.assign(c=lab).groupby('c'); fh = g.food_share.mean().idxmax(); mm = q.assign(c=lab)[q.target.notna()]
    OUT['sensitivity'][str(f)] = dict(
        shares={k: float(q[f'{k}_share'].mean()) for k in CAT}, median_total=float(q.total_spend.median()),
        rf_auc=score(rf_grid(), Me[FEAT].values, Me.target.astype(int).values)['roc_auc'],
        food_heavy_n=int((lab == fh).sum()), food_heavy_ran_out=float(mm[mm.c == fh].target.mean()), food_heavy_clear=int((mm.c == fh).sum()),
        food_heavy_p=float(stats.fisher_exact(pd.crosstab(mm.c == fh, mm.target))[1]), ari_vs_main=float(adjusted_rand_score(base, lab)))

# 5. cluster stability: refit on bootstrap samples, compare labels for all students
ari = []
for b in range(200):
    i = rng.integers(0, len(X0), len(X0))
    ari.append(adjusted_rand_score(base, KMeans(3, n_init=10, random_state=b).fit(X0[i]).predict(X0)))
OUT['cluster_stability'] = dict(mean_ari=np.mean(ari), median_ari=np.median(ari), n=200)
json.dump(OUT, open('outputs/robustness.json', 'w'), indent=1, default=float)
print(json.dumps(OUT, indent=1, default=float))
