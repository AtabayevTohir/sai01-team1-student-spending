"""Stage 3: cleaning. Reads data/raw/survey_raw.csv (never modified), writes outputs/survey_clean.csv + outputs/cleaning_log.txt"""
import os, re, numpy as np, pandas as pd
os.makedirs('outputs/figures', exist_ok=True)

raw = pd.read_csv('data/raw/survey_raw.csv')
log = []
d = pd.DataFrame()
c = raw.columns
d['year'] = raw[c[1]]
d['living'] = raw[c[2]].replace({'Rented accomodation': 'Rented'})
d['source'] = raw[c[3]].replace({'Scholarship/ stipend': 'Scholarship'})
income_map = {'Under 500,000': 250_000, '500,000-999,999': 750_000, '1,000,000-1,499,999': 1_250_000,
              '1,500,000-2,499,999': 2_000_000, 'more than 2,500,000': 3_000_000}
income_ord = {k: i for i, k in enumerate(income_map)}
d['income_band'] = raw[c[4]]
d['income_mid'] = raw[c[4]].map(income_map)
d['income_ord'] = raw[c[4]].map(income_ord)
d['budget'] = raw[c[5]].replace({'Yes, mentally': 'Mental', 'Yes, written/app': 'Written'})

FAMILY_ZERO = ['live with my family', 'bought as a family', 'not my responsibility']

def parse_amount(v, col, last_upper):
    """Return (value, rule) for one spending answer."""
    if pd.isna(v): return np.nan, 'blank'
    s = str(v).strip().lower()
    if any(k in s for k in FAMILY_ZERO): return 0.0, 'family-provided -> 0'
    if s in {'.', 'i dunno'} or 'не знаю' in s: return np.nan, 'unreadable -> blank'
    if '$' in s: return np.nan, 'foreign currency -> blank'
    s2 = s.replace('sum', '').replace('~', '').replace('примерно', '').replace('maybe', '').strip()
    # survey range options
    m = re.fullmatch(r'under ([\d,\s]+)', s2)
    if m: return float(re.sub(r'\D', '', m.group(1))) / 2, 'range "under X" -> X/2'
    m = re.fullmatch(r'more than ([\d,\s]+)', s2)
    if m: return float(re.sub(r'\D', '', m.group(1))), 'range "more than X" -> X'
    if s2 == 'more': return last_upper, 'range "more" -> top bracket bound'
    m = re.fullmatch(r'([\d,\s]+)-\s*([\d,\s]+)', s2)
    if m:
        a, b = float(re.sub(r'\D', '', m.group(1))), float(re.sub(r'\D', '', m.group(2)))
        if b < 10_000: return np.nan, 'ambiguous range -> blank'
        return (a + b) / 2, 'range -> midpoint'
    # typed amounts
    s3 = re.sub(r'\(.*?\)', '', s2).replace(' ', '').replace('+', '')
    m = re.fullmatch(r'([\d.,]+)(k|mln)?', s3)
    if m:
        num = float(m.group(1).replace(',', ''))
        mult = {'k': 1e3, 'mln': 1e6}.get(m.group(2), 1)
        return num * mult, ('shorthand k/mln converted' if m.group(2) else 'typed number')
    return np.nan, 'unparsed -> blank'

cats = {'food': (c[7], None), 'housing': (c[8], None), 'transport': (c[9], None),
        'entertainment': (c[10], None), 'shopping': (c[11], None), 'education': (c[12], 1_000_000)}
rules = {}
for k, (col, top) in cats.items():
    vals = [parse_amount(v, col, top) for v in raw[col]]
    d[k] = [v for v, _ in vals]
    for _, r in vals: rules[r] = rules.get(r, 0) + 1
# implausibly small typed numbers (< 1,000 UZS but non-zero) -> blank
for k in cats:
    bad = (d[k] > 0) & (d[k] < 1000)
    if bad.any(): log.append(f'{k}: {bad.sum()} implausible value(s) < 1,000 UZS set blank'); d.loc[bad, k] = np.nan

CAT = list(cats)
d['n_cat_answered'] = d[CAT].notna().sum(axis=1)
d['total_spend'] = d[CAT].sum(axis=1, min_count=1)
d.loc[d['n_cat_answered'] < 5, 'total_spend'] = np.nan
for k in CAT: d[f'{k}_share'] = d[k] / d['total_spend']
d['spend_to_income'] = d['total_spend'] / d['income_mid']

track_ord = {'Never': 0, 'Rarely': 1, 'Montly': 2, 'Weekly': 3, 'Daily': 4}
d['tracking'] = raw[c[13]].replace({'Montly': 'Monthly'})
d['tracking_ord'] = raw[c[13]].map(track_ord)
d['ran_out'] = raw[c[14]]
d['target'] = raw[c[14]].map({'Yes': 1, 'No': 0})
first_ord = {'Lower': 0, 'About the same': 1, 'A little higher': 2, 'Much higher': 3}
d['first_half'] = raw[c[15]]
d['first_half_ord'] = raw[c[15]].map(first_ord)
unpl_ord = {'Never': 0, 'Rarely': 1, 'Sometimes': 2, 'Often': 3, 'Very often': 4}
d['unplanned'] = raw[c[16]]
d['unplanned_ord'] = raw[c[16]].map(unpl_ord)
d['features_wanted'] = raw[c[17]]
d['saved'] = raw[c[18]]
d['reminder'] = raw[c[19]]

log.insert(0, f'Raw rows: {len(raw)}, columns: {raw.shape[1]}; exact duplicate responses: {raw.duplicated(subset=c[1:]).sum()}')
log.append('Unlabelled last column (filled by only %d early respondents, no question text) dropped.' % raw[c[20]].notna().sum())
log.append('"Approximate total amount you budgeted" column not used: many implausible entries (e.g. 1, 2, 850) and conflicts with the yes/no budget answer.')
log.append('Spending parse rules applied (cells): ' + '; '.join(f'{k}: {v}' for k, v in sorted(rules.items(), key=lambda x: -x[1])))
log.append(f'Respondents with >=5 of 6 categories (usable spending total): {d.total_spend.notna().sum()}')
log.append(f'Clear Yes/No shortage answers (model set): {d.target.notna().sum()} (Yes {int(d.target.sum())}, No {int((d.target==0).sum())})')
d.to_csv('outputs/survey_clean.csv', index=False)
open('outputs/cleaning_log.txt', 'w').write('\n'.join(log))
print('\n'.join(log))
print(d[CAT + ['total_spend']].describe().round(0).T)
