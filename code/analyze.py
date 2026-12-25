"""Stage 4: EDA, statistical tests, clustering, classification. Writes figures to outputs/figures/ and results to outputs/results.json"""
import json, warnings, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedShuffleSplit, GridSearchCV,
                                     cross_validate, StratifiedKFold)
from sklearn.inspection import permutation_importance
warnings.filterwarnings('ignore')

BLUE, ORANGE, AQUA, INK, MUTED, GRID = '#257de0', '#f47230', '#00b894', '#1f1f1f', '#6b6b6b', '#e7e7e7'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.edgecolor': '#c2c2c2',
                     'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.titleweight': 'bold',
                     'axes.titlesize': 11, 'axes.titlelocation': 'left'})
def save(fig, name): fig.tight_layout(); fig.savefig(f'outputs/figures/{name}.png', dpi=200); plt.close(fig)

d = pd.read_csv('outputs/survey_clean.csv')
R = {}
CAT = ['food', 'housing', 'transport', 'entertainment', 'shopping', 'education']
NICE = {'food': 'Food & groceries', 'housing': 'Housing & utilities', 'transport': 'Transport',
        'entertainment': 'Entertainment & cafes', 'shopping': 'Shopping & personal', 'education': 'Education & supplies'}

# ---------- sample profile ----------
R['n'] = len(d)
for col in ['year', 'living', 'source', 'income_band', 'budget', 'tracking', 'ran_out', 'first_half', 'unplanned', 'saved', 'reminder']:
    R[f'cnt_{col}'] = d[col].value_counts().to_dict()

# ---------- outliers (IQR on total spend) ----------
q1, q3 = d.total_spend.quantile([.25, .75]); fence = q3 + 1.5 * (q3 - q1)
R['iqr_fence'] = fence; R['n_outliers'] = int((d.total_spend > fence).sum())
R['outlier_values'] = d.loc[d.total_spend > fence, 'total_spend'].tolist()
s2i_cap = d.spend_to_income.quantile(.95)
d['s2i_w'] = d.spend_to_income.clip(upper=s2i_cap)   # winsorised for modelling
R['s2i_cap'] = s2i_cap

# ---------- spending structure ----------
sp = d[d.total_spend.notna()]
R['n_spend'] = len(sp)
R['median_total'] = sp.total_spend.median(); R['mean_total'] = sp.total_spend.mean()
R['median_by_cat'] = sp[CAT].median().to_dict()
R['mean_share'] = {k: sp[f'{k}_share'].mean() for k in CAT}
R['median_s2i'] = sp.spend_to_income.median()
R['pct_spend_over_income'] = (sp.spend_to_income > 1).mean()

sh = pd.Series(R['mean_share']).sort_values()
fig, ax = plt.subplots(figsize=(6.4, 3.2))
ax.barh([NICE[k] for k in sh.index], sh.values * 100, color=BLUE, height=0.6)
for i, v in enumerate(sh.values): ax.text(v * 100 + 0.6, i, f'{v*100:.0f}%', va='center', color=INK)
ax.set_xlabel('Average share of last month\'s spending (%)'); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.set_title(f'Figure 1. Where student money goes (n = {len(sp)})'); save(fig, 'fig1_shares')

# ---------- shortage rate ----------
clear = d[d.target.notna()]
R['n_clear'] = len(clear); R['n_yes'] = int(clear.target.sum()); R['n_no'] = int((clear.target == 0).sum())
R['rate_clear'] = clear.target.mean(); R['rate_all_lower'] = R['n_yes'] / len(d)

# ---------- group comparisons (Fisher exact, 2x2) ----------
def fisher(mask, label):
    m = mask[clear.index]
    a = int(clear.target[m].sum()); b = int(m.sum()) - a
    c_ = int(clear.target[~m].sum()); e = int((~m).sum()) - c_
    orr, p = stats.fisher_exact([[a, b], [c_, e]])
    return dict(label=label, grp_n=a + b, grp_rate=a / (a + b), oth_n=c_ + e, oth_rate=c_ / (c_ + e), odds_ratio=orr, p=p)
tests = [
    fisher(d.unplanned.isin(['Often', 'Very often']), 'Unplanned purchases often / very often'),
    fisher(d.first_half == 'Much higher', 'First half of month "much higher" spending'),
    fisher(d.spend_to_income > 1, 'Spent more than monthly money available'),
    fisher(d.tracking.isin(['Daily', 'Weekly']), 'Tracks spending daily / weekly'),
    fisher(d.budget == 'Written', 'Written / app budget'),
    fisher(d.budget != 'No', 'Any budget (mental or written)'),
    fisher(d.living == 'Dormitory', 'Lives in dormitory'),
    fisher(d.year == '1st year', '1st-year student'),
]
R['tests'] = tests
# ordinal trend: unplanned purchase frequency vs ran out (Spearman)
rho, p = stats.spearmanr(clear.unplanned_ord, clear.target); R['spearman_unplanned'] = (rho, p)
rho2, p2 = stats.spearmanr(clear.first_half_ord, clear.target, nan_policy='omit'); R['spearman_firsthalf'] = (rho2, p2)
mw = stats.mannwhitneyu(clear.loc[clear.target == 1, 'spend_to_income'].dropna(), clear.loc[clear.target == 0, 'spend_to_income'].dropna())
R['mw_s2i'] = dict(p=mw.pvalue, med_yes=clear.loc[clear.target == 1, 'spend_to_income'].median(), med_no=clear.loc[clear.target == 0, 'spend_to_income'].median())
# chi-square: saved money vs ran out
sv = clear[clear.saved.isin(['Yes', 'No'])]
ct = pd.crosstab(sv.saved, sv.target); R['saved_vs_ranout'] = dict(table=ct.to_dict(), p=stats.fisher_exact(ct.values)[1])

# fig 2: shortage rate by unplanned frequency
order = ['Never', 'Rarely', 'Sometimes', 'Often', 'Very often']
g = clear.groupby('unplanned').target.agg(['mean', 'size']).reindex(order).dropna()
g.loc['Never/Rarely'] = [clear[clear.unplanned.isin(['Never', 'Rarely'])].target.mean(), clear.unplanned.isin(['Never', 'Rarely']).sum()]
g.loc['Often/Very often'] = [clear[clear.unplanned.isin(['Often', 'Very often'])].target.mean(), clear.unplanned.isin(['Often', 'Very often']).sum()]
g = g.loc[['Never/Rarely', 'Sometimes', 'Often/Very often']]
R['rate_by_unplanned'] = g.to_dict('index')
fig, ax = plt.subplots(figsize=(6.4, 3.0))
ax.bar(g.index, g['mean'] * 100, color=BLUE, width=0.55)
for i, (m, n) in enumerate(g.values): ax.text(i, m * 100 + 2, f'{m*100:.0f}%  (n={int(n)})', ha='center', color=INK)
ax.set_ylim(0, 100); ax.set_ylabel('Ran out of money (%)'); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.set_xlabel('How often unplanned purchases affect the budget')
ax.set_title(f'Figure 2. Shortage rate rises with unplanned purchases (n = {len(clear)})'); save(fig, 'fig2_unplanned')

# fig 3: category correlation heatmap (Spearman)
corr = sp[CAT].corr(method='spearman'); R['corr'] = corr.round(2).to_dict()
pv = pd.DataFrame(index=CAT, columns=CAT, dtype=float)
for a in CAT:
    for b in CAT: pv.loc[a, b] = stats.spearmanr(sp[a], sp[b], nan_policy='omit')[1]
R['corr_p'] = pv.to_dict()
fig, ax = plt.subplots(figsize=(5.6, 4.4))
im = ax.imshow(corr.values, cmap='Blues', vmin=0, vmax=1)
lab = ['Food', 'Housing', 'Transport', 'Entertain.', 'Shopping', 'Education']
ax.set_xticks(range(6), lab, rotation=35, ha='right'); ax.set_yticks(range(6), lab)
for i in range(6):
    for j in range(6):
        v = corr.values[i, j]; star = '*' if (i != j and pv.values[i, j] < .05) else ''
        ax.text(j, i, f'{v:.2f}{star}', ha='center', va='center', color='white' if v > .6 else INK, fontsize=9)
ax.spines[:].set_visible(False); fig.colorbar(im, ax=ax, fraction=0.04, label='Spearman ρ')
ax.set_title('Figure 3. Spending categories move together\n(* p < 0.05)'); save(fig, 'fig3_corr')

# ---------- clustering on spending shares ----------
SH = [f'{k}_share' for k in CAT]
X = StandardScaler().fit_transform(sp[SH])
sil = {k: silhouette_score(X, KMeans(k, n_init=50, random_state=42).fit_predict(X)) for k in range(2, 7)}
R['silhouette'] = sil
best_k = 3  # chosen: see report (interpretable, silhouette reported)
km = KMeans(best_k, n_init=50, random_state=42).fit(X)
sp = sp.assign(cluster=km.labels_)
prof = sp.groupby('cluster')[SH + ['total_spend', 'spend_to_income']].agg(['mean', 'median'])
cl = sp.groupby('cluster').agg(n=('food', 'size'), food=('food_share', 'mean'), housing=('housing_share', 'mean'),
                               transport=('transport_share', 'mean'), ent=('entertainment_share', 'mean'),
                               shop=('shopping_share', 'mean'), edu=('education_share', 'mean'),
                               med_total=('total_spend', 'median'), ran_out=('target', 'mean'), n_clear=('target', 'count'),
                               dorm=('living', lambda s: (s == 'Dormitory').mean()))
R['clusters'] = cl.round(3).to_dict('index'); R['sil_k3'] = sil[3]
print(cl.round(2))
# name clusters by dominant share
def name(r):
    top = max(['food', 'housing', 'transport', 'ent', 'shop', 'edu'], key=lambda k: r[k])
    return {'food': 'Food-focused', 'housing': 'Housing-heavy', 'ent': 'Lifestyle spenders', 'shop': 'Lifestyle spenders',
            'edu': 'Study-focused', 'transport': 'Commuters'}[top]
fi = cl.food.idxmax(); li = (cl.ent + cl.shop).idxmax(); bi = ({0, 1, 2} - {fi, li}).pop()
fi, bi, li = int(fi), int(bi), int(li)
names = {fi: 'Food-heavy', bi: 'Balanced', li: 'Lifestyle & mobility'}
mm = sp[sp.target.notna()]
R['cluster_fisher'] = {names[k]: stats.fisher_exact(pd.crosstab(mm.cluster == k, mm.target).values)[1] for k in range(3)}
R['cluster_names'] = names
sp.assign(cluster_name=sp.cluster.map(names))[['cluster', 'cluster_name']].to_csv('outputs/clusters.csv')

# fig 4: cluster profile (grouped bars, 3 series => slots 1-3)
cols = [BLUE, ORANGE, AQUA]
fig, ax = plt.subplots(figsize=(6.8, 3.4)); w = 0.26; x = np.arange(6)
for j, (i, r) in enumerate(cl.loc[[fi, bi, li]].iterrows()):
    vals = [r['food'], r['housing'], r['transport'], r['ent'], r['shop'], r['edu']]
    ax.bar(x + (j - 1) * w, np.array(vals) * 100, w - 0.02, color=cols[j], label=f'{names[i]} (n={int(r["n"])}; {r["ran_out"]*100:.0f}% ran out)')
ax.set_xticks(x, lab); ax.set_ylabel('Average share of spending (%)'); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=9); ax.set_title(f'Figure 4. Three student spending profiles (K-Means, k = 3, n = {len(sp)})'); save(fig, 'fig4_clusters')

# ---------- classification ----------
d['budget_ord'] = d.budget.map({'No': 0, 'Mental': 1, 'Written': 2})
d['dorm'] = (d.living == 'Dormitory').astype(int); d['first_year'] = (d.year == '1st year').astype(int)
d['family_src'] = (d.source == 'Family support').astype(int)
FEAT = ['unplanned_ord', 'first_half_ord', 's2i_w', 'tracking_ord', 'budget_ord', 'income_ord',
        'food_share', 'entertainment_share', 'shopping_share', 'dorm', 'first_year', 'family_src']
FN = {'unplanned_ord': 'Unplanned purchase frequency', 'first_half_ord': 'Early-month spending intensity',
      's2i_w': 'Spend-to-income ratio', 'tracking_ord': 'Tracking frequency', 'budget_ord': 'Budget type',
      'income_ord': 'Monthly money band', 'food_share': 'Food share', 'entertainment_share': 'Entertainment share',
      'shopping_share': 'Shopping share', 'dorm': 'Lives in dormitory', 'first_year': '1st-year student', 'family_src': 'Family-funded'}
M = d[d.target.notna()].copy()
for f in FEAT: M[f] = M[f].fillna(M[f].median())   # median imputation (few gaps)
Xm, y = M[FEAT].values, M.target.astype(int).values
R['model_n'] = len(M)

models = {
    'Majority baseline': DummyClassifier(strategy='most_frequent'),
    'Logistic Regression': GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced')),
                                        {'logisticregression__C': [0.03, 0.1, 0.3, 1, 3]}, cv=StratifiedKFold(4, shuffle=True, random_state=0), scoring='f1'),
    'Random Forest': GridSearchCV(RandomForestClassifier(random_state=42, class_weight='balanced', n_jobs=1),
                                  {'n_estimators': [150], 'max_depth': [3, 5], 'min_samples_leaf': [2, 4]},
                                  cv=StratifiedKFold(4, shuffle=True, random_state=0), scoring='f1'),
    'Gradient Boosting': GridSearchCV(GradientBoostingClassifier(random_state=42),
                                      {'n_estimators': [50, 150], 'max_depth': [1, 2], 'learning_rate': [0.05, 0.1]},
                                      cv=StratifiedKFold(4, shuffle=True, random_state=0), scoring='f1'),
}
scoring = {'accuracy': 'accuracy', 'precision': 'precision', 'recall': 'recall', 'f1': 'f1', 'roc_auc': 'roc_auc', 'bal_acc': 'balanced_accuracy'}
res = {}
cv_main = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
cv_8020 = StratifiedShuffleSplit(n_splits=25, test_size=0.2, random_state=42)
for nm, mdl in models.items():
    a = cross_validate(mdl, Xm, y, cv=cv_main, scoring=scoring, error_score=np.nan, n_jobs=-1)
    b = cross_validate(mdl, Xm, y, cv=cv_8020, scoring=scoring, error_score=np.nan, n_jobs=-1)
    res[nm] = {k: float(np.nanmean(a[f'test_{k}'])) for k in scoring}
    res[nm].update({f'{k}_sd': float(np.nanstd(a[f'test_{k}'])) for k in scoring})
    res[nm].update({f'h_{k}': float(np.nanmean(b[f'test_{k}'])) for k in scoring})
    print(nm, {k: round(v, 3) for k, v in res[nm].items() if not k.endswith('_sd')})
R['models'] = res
# best params on full data
for nm in ['Logistic Regression', 'Random Forest', 'Gradient Boosting']:
    models[nm].fit(Xm, y); R[f'params_{nm}'] = models[nm].best_params_

# interpretation: LR standardized coefficients + RF permutation importance
lr = models['Logistic Regression'].best_estimator_
coef = pd.Series(lr[-1].coef_[0], index=FEAT).sort_values(key=abs, ascending=False)
R['lr_coef'] = coef.round(3).to_dict()
rf = models['Random Forest'].best_estimator_
pi = permutation_importance(rf, Xm, y, n_repeats=20, random_state=42, scoring='roc_auc')
imp = pd.Series(pi.importances_mean, index=FEAT).sort_values(ascending=False)
R['rf_perm'] = imp.round(4).to_dict()
R['rf_gini'] = pd.Series(rf.feature_importances_, index=FEAT).sort_values(ascending=False).round(3).to_dict()

top = coef.head(8)[::-1]
fig, ax = plt.subplots(figsize=(6.4, 3.4))
ax.barh([FN[i] for i in top.index], top.values, color=[ORANGE if v > 0 else BLUE for v in top.values], height=0.6)
ax.axvline(0, color='#c2c2c2', lw=1); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
for i, v in enumerate(top.values): ax.text(v + (0.03 if v > 0 else -0.03), i, f'{v:+.2f}', va='center', ha='left' if v > 0 else 'right', color=INK, fontsize=9)
ax.set_xlabel('Standardised coefficient (+ = higher risk)')
lo, hi = top.min(), top.max(); ax.set_xlim(min(lo * 2.2, -0.2), max(hi * 1.3, 0.2))
fig.suptitle('Figure 6. What predicts running out of money (Logistic Regression)', x=0.01, ha='left', fontweight='bold', fontsize=11); save(fig, 'fig6_coef')

# fig 5: model comparison (single measure: F1 + AUC as two small panels avoided -> one bar per model for F1, AUC in table)
names_m = list(res)
fig, ax = plt.subplots(figsize=(6.4, 2.9))
vals = [res[m]['roc_auc'] for m in names_m]
ax.bar(names_m, vals, color=[MUTED] + [BLUE] * 3, width=0.55)
for i, v in enumerate(vals): ax.text(i, v + 0.015, f'{v:.2f}', ha='center', color=INK)
ax.axhline(0.5, color='#c2c2c2', ls='--', lw=1); pass
ax.set_ylim(0, 1); ax.set_ylabel('ROC-AUC (repeated 5-fold CV)'); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.set_title(f'Figure 5. Model comparison on {len(M)} students'); save(fig, 'fig5_models')

# ---------- features wanted ----------
fw = d.features_wanted.dropna().str.split(';').explode().str.strip()
fw = fw[fw != 'None'].value_counts(); R['features'] = fw.to_dict()
fig, ax = plt.subplots(figsize=(6.4, 2.8))
fs = fw.sort_values()
ax.barh(fs.index, fs.values / len(d) * 100, color=BLUE, height=0.6)
for i, v in enumerate(fs.values): ax.text(v / len(d) * 100 + 1, i, f'{v/len(d)*100:.0f}%  ({v})', va='center', color=INK)
ax.set_xlim(0, 85); ax.set_xlabel('% of respondents choosing the feature (multi-select)')
ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
fig.suptitle(f'Figure 7. Which budgeting feature students want (n = {len(d)})', x=0.01, ha='left', fontweight='bold', fontsize=11); save(fig, 'fig7_features')

json.dump(R, open('outputs/results.json', 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
print(json.dumps({k: R[k] for k in ['n_spend', 'median_total', 'mean_total', 'median_by_cat', 'mean_share', 'median_s2i', 'pct_spend_over_income',
                                     'n_clear', 'n_yes', 'rate_clear', 'tests', 'spearman_unplanned', 'spearman_firsthalf', 'mw_s2i', 'saved_vs_ranout',
                                     'silhouette', 'cluster_names', 'lr_coef', 'rf_perm', 'features', 'n_outliers', 'outlier_values', 'iqr_fence', 's2i_cap']},
                 indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
for nm in ['Logistic Regression', 'Random Forest', 'Gradient Boosting']: print(nm, R[f'params_{nm}'])
