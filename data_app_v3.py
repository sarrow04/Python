# データ分析アプリ v3（Streamlit）  2026-12-24
# 変更履歴
#   v3: ヒストグラムの棒が細い線になる表示の崩れなど、グラフの見た目を修正
#   v2: 「❓ 使い方」を追加（押したときだけ出る）
#   v1: 新規作成。データ確認／前処理／表の結合／集計／グラフ・相関／A/Bテスト／課題発見／差の差／機械学習／クラスタリング
import io
import re
import unicodedata

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from pandas.api import types as pt
from scipy import stats

# ==================== 設定（ここだけ変える） ====================
# 【タイトル】何の設定か: 画面の一番上とブラウザのタブに出る名前
#   入れ方: 文字列  例: 'データ探偵事務所 分析室'   空のとき: タイトルが空欄になる（動作には影響なし）
APP_TITLE = 'データ分析アプリ'
# 【有意水準】何の設定か: A/Bテストなどで「偶然とは考えにくい」と判定する基準
#   入れ方: 0より大きく1より小さい数  例: 0.05（信頼区間は95%になる）   空は不可（0.05に戻す）
ALPHA = 0.05
# 【種類数の上限】何の設定か: 値の種類がこの数以下の列を「カテゴリ列」として選択肢に出す
#   入れ方: 整数  例: 50。大きくすると、種類の多い列も集計軸に選べる   空は不可（50に戻す）
MAX_CATS = 50
# 【乱数の種】何の設定か: 機械学習などで毎回同じ結果にするための番号
#   入れ方: 整数  例: 42   空は不可（42に戻す）
SEED = 42
# ================================================================

BLUE, ORANGE = '#2F6FB5', '#D9822B'
st.set_page_config(page_title=APP_TITLE or 'app', page_icon='🔍', layout='wide', initial_sidebar_state='collapsed')
S = st.session_state


# ---------- 共通の道具 ----------
def read_table(raw, name):
    """CSV / Excel を読む。CSVは文字コードを順に試す"""
    if name.lower().endswith(('.xlsx', '.xls')):
        return pd.read_excel(io.BytesIO(raw))
    for enc in ('utf-8-sig', 'cp932'):
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError('文字コードを判定できません。UTF-8 か Shift-JIS で保存し直してください')


def sample_data():
    r = np.random.default_rng(1)
    n = 1200
    route = r.choice(['求人媒体A', '求人媒体B', 'リファラル', '人材紹介', '自社サイト'], n, p=[.35, .3, .1, .15, .1])
    hours = r.gamma(2, 15, n).round(1)
    p = np.select([route == 'リファラル', route == '求人媒体A'], [.36, .14], .22) * np.where(hours < 24, 1.3, .8)
    u = r.random(n)
    day = pd.Timestamp('2026-01-05') + pd.to_timedelta(r.integers(0, 330 * 24, n), unit='h')
    status = np.select([u < p, u < p + .08, u < p + .45], ['入社', '内定辞退', '不採用'], '選考辞退')
    reach = r.random(n)
    d = pd.DataFrame({'応募ID': [f'A{i:05}' for i in range(n)], '応募日': day.strftime('%Y-%m-%d %H:%M'), '応募経路': route,
                      '年齢': r.integers(20, 60, n).astype(float), '初回連絡までの時間(h)': hours,
                      '希望時給': [f'{v:,}円' for v in r.integers(120, 200, n) * 10],
                      '職種': r.choice(['営業', '営業 ', '事務', '製造', 'なし'], n), '最終ステータス': status})
    ok = np.isin(status, ['入社', '内定辞退'])
    d['書類通過日'] = np.where(ok | (reach < .6), (day + pd.Timedelta(days=3)).strftime('%Y-%m-%d'), None)
    d['面接日'] = np.where(ok | (reach < .35), (day + pd.Timedelta(days=8)).strftime('%Y-%m-%d'), None)
    d['内定日'] = np.where(ok, (day + pd.Timedelta(days=15)).strftime('%Y-%m-%d'), None)
    d.loc[r.random(n) < .05, '初回連絡までの時間(h)'] = np.nan
    d.loc[r.random(n) < .03, '応募経路'] = None
    d.loc[r.choice(n, 4, replace=False), '年齢'] = 999
    return pd.concat([d, d.head(5)], ignore_index=True)


def to_date(s):
    return s if pt.is_datetime64_any_dtype(s) else pd.to_datetime(s.astype('string'), errors='coerce', format='mixed')


def to_number(s):
    """「1,200円」「446万円」→ 1200 / 446。全角も半角にしてから、数字以外を取り除く"""
    if pt.is_numeric_dtype(s):
        return s.astype(float)
    t = s.astype('string').map(lambda x: unicodedata.normalize('NFKC', x), na_action='ignore').astype('string')
    return pd.to_numeric(t.str.replace(r'[^0-9.\-]', '', regex=True).replace('', pd.NA), errors='coerce').astype(float)


def is_date_like(s):
    if pt.is_datetime64_any_dtype(s):
        return True
    if pt.is_numeric_dtype(s) or pt.is_bool_dtype(s):
        return False
    x = s.dropna().astype(str).head(200)
    if x.empty or not x.str.contains(r'\d{4}\s*[-/年]\s*\d{1,2}\s*[-/月]\s*\d{1,2}').mean() > .8:
        return False
    return pd.to_datetime(x, errors='coerce', format='mixed').notna().mean() > .8


def is_id_like(s):
    x = s.dropna()
    if len(x) <= 20 or pt.is_float_dtype(s) or x.nunique() / len(x) <= .95:
        return False
    # 整数の列は、金額や面積かもしれないので、列名が ID らしいときだけ ID とみなす
    return not pt.is_numeric_dtype(s) or bool(re.search(r'(^|[_\s])(id|no|code|key)$|ID$|Id$|番号|コード', str(s.name)))


def cols_of(df):
    """列を 数値・日付・カテゴリ に分ける"""
    date = [c for c in df if is_date_like(df[c])]
    num = [c for c in df if pt.is_numeric_dtype(df[c]) and not pt.is_bool_dtype(df[c]) and c not in date]
    cat = [c for c in df if c not in date and 1 <= df[c].nunique() <= MAX_CATS and (c not in num or df[c].nunique() <= 10)]
    return num, date, cat


def pick(label, options, hints=(), key=None, **kw):
    """列名の手がかりから初期値を選ぶセレクトボックス"""
    options = list(options)
    i = next((j for h in hints for j, o in enumerate(options) if h.lower() in str(o).lower()), 0)
    return st.selectbox(label, options, index=i if options else None, key=key, **kw)


def need(ok, msg):
    if not ok:
        st.info(msg)
        st.stop()


def show(df, **kw):
    st.dataframe(df, width='stretch', **kw)


def chart(c, h=320):
    st.altair_chart(c.properties(height=h).configure_axisY(labelOverlap=False).configure_legend(columns=2, labelLimit=300), width='stretch')


def download(df, name, label='CSVをダウンロード'):
    st.download_button('📥 ' + label, df.to_csv(index=False).encode('utf-8-sig'), name, 'text/csv')


def metrics(items):
    """数字を横に並べる（スマホでも縦に長くならない）"""
    with st.container(horizontal=True):
        for k, v, *delta in items:
            st.metric(k, v, *delta, width='content')


def hit(s, vals):
    return s.astype('string').str.strip().isin([str(v) for v in vals]).astype(int)


def values_of(s):
    return s.dropna().astype('string').str.strip().value_counts().index.tolist()


def esc(c):
    """列名の . [ ] : を Altair が記号と解釈しないように、描画用の安全な名前の表を作るための接頭辞"""
    return re.sub(r'([.\[\]:\\\'"])', r'\\\1', str(c))


def F(c, kind, **kw):
    return dict(field=esc(c), type=kind, title=str(c), **kw)


def set_df(new, label):
    S.history.append((label, S.df))
    S.history = S.history[-10:]
    S.df = new.reset_index(drop=True)


def load(df, name):
    df.columns = [str(c).strip() for c in df.columns]
    S.df, S.name, S.history = df, name, []


# ---------- 1. データ確認 ----------
def page_check(df):
    num, date, cat = cols_of(df)
    metrics([('行数', f'{len(df):,}'), ('列数', df.shape[1]), ('欠損のある列', int(df.isna().any().sum())), ('完全に同じ行', f'{int(df.duplicated().sum()):,}')])

    issues = []
    for col in df:
        s = df[col]
        na = s.isna().mean()
        if na > 0:
            issues.append((col, '欠損', f'{int(s.isna().sum()):,}件（{na:.1%}）', '欠損を処理'))
        if pt.is_numeric_dtype(s) and not pt.is_bool_dtype(s):
            q1, q3 = s.quantile([.25, .75])
            n = int(((s < q1 - 3 * (q3 - q1)) | (s > q3 + 3 * (q3 - q1))).sum())
            if n and q3 > q1:
                issues.append((col, 'とても離れた値', f'{n:,}件（最小 {s.min():g}／最大 {s.max():g}）', '外れ値を処理'))
        elif not pt.is_datetime64_any_dtype(s) and not pt.is_bool_dtype(s):
            x = s.dropna().astype(str)
            if x.empty:
                continue
            if col in date:
                issues.append((col, '日付が文字のまま', x.iloc[0], '日付に変換'))
                continue
            if x.str.contains(r'\d').mean() > .9 and to_number(x).notna().mean() > .9 and x.str.fullmatch(r'[\d,.\-¥￥\s]*[円万点%％個人歳]*').mean() > .9:
                issues.append((col, '数値が文字のまま', x.iloc[0], '数値に変換'))
            y = x.map(lambda v: unicodedata.normalize('NFKC', v).strip())
            if (y != x).any():
                issues.append((col, '前後の空白・全角のゆれ', f'{int((y != x).sum()):,}件', '文字を整える'))
            n = int(y.isin(['-', 'なし', '不明', 'N/A', 'null', 'None', '']).sum())
            if n:
                issues.append((col, '「なし」「不明」などの文字', f'{n:,}件', '文字を整える'))
    if df.duplicated().any():
        issues.append(('（全列）', '完全に同じ行', f'{int(df.duplicated().sum()):,}行', '重複を削除'))
    st.subheader('見つかった問題点')
    if issues:
        show(pd.DataFrame(issues, columns=['列', '問題', '内容', '前処理で選ぶ操作']), hide_index=True)
    else:
        st.success('目立った問題はありません')

    st.subheader('列の一覧')
    kind = lambda c: '日付' if c in date else 'ID候補' if is_id_like(df[c]) else '数値' if c in num else '文字・カテゴリ'
    show(pd.DataFrame({'列': df.columns, '種類': [kind(c) for c in df], '型': [str(t) for t in df.dtypes], '欠損数': df.isna().sum().values,
                       '値の種類': df.nunique().values, '例': [' / '.join(map(str, df[c].dropna().unique()[:3])) for c in df]}), hide_index=True)
    if num:
        st.subheader('数値の統計量')
        t = df[num].describe().T
        t.columns = ['件数', '平均', '標準偏差', '最小', '25%', '中央値', '75%', '最大']
        show(t.round(2))
    if cat:
        st.subheader('値の内訳')
        c = pick('列', cat, key='chk_cat')
        v = df[c].astype('string').fillna('（欠損）').value_counts()
        show(pd.DataFrame({'値': v.index, '件数': v.values, '割合(%)': (v.values / len(df) * 100).round(1)}), hide_index=True)
    st.subheader('データ')
    show(df.head(200))


# ---------- 2. 前処理 ----------
def op_text(df):
    obj = [c for c in df if not pt.is_numeric_dtype(df[c]) and not pt.is_datetime64_any_dtype(df[c])]
    cols = st.multiselect('対象の列', obj, default=obj)
    words = st.text_input('欠損として扱う言葉（カンマ区切り）', '-, なし, 不明, N/A, null')
    bad = {w.strip() for w in words.split(',')} | {''}
    case = st.selectbox('英字の大文字・小文字', ['そのまま', '小文字にそろえる', '大文字にそろえる'])

    def run():
        out = df.copy()
        for c in cols:
            s = out[c].astype('string').map(lambda x: re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', x)).strip(), na_action='ignore').astype('string')
            s = s.str.lower() if case.startswith('小') else s.str.upper() if case.startswith('大') else s
            out[c] = s.mask(s.isin(bad)).astype(object).where(lambda x: x.notna(), None)
        return out
    return run, bool(cols)


def op_num(df):
    cand = [c for c in df if not pt.is_numeric_dtype(df[c]) and not pt.is_datetime64_any_dtype(df[c])]
    cols = st.multiselect('対象の列（「1,200円」「446万円」など）', cand)
    mul = st.number_input('変換後に掛ける数（万円→円なら 10000）', value=1.0)
    for c in cols:
        bad = df[c][to_number(df[c]).isna() & df[c].notna()]
        if len(bad):
            st.warning(f'「{c}」は {len(bad):,}件が数値にできず欠損になります: {" / ".join(map(str, bad.unique()[:5]))}')
    return lambda: df.assign(**{c: to_number(df[c]) * mul for c in cols}), bool(cols)


def op_date(df):
    dl = [c for c in df if is_date_like(df[c])]
    cols = st.multiselect('対象の列', [c for c in df if not pt.is_numeric_dtype(df[c])], default=[c for c in dl if not pt.is_datetime64_any_dtype(df[c])])
    for c in cols:
        n = int((to_date(df[c]).isna() & df[c].notna()).sum())
        if n:
            st.warning(f'「{c}」は {n:,}件が日付にできず欠損になります')
    return lambda: df.assign(**{c: to_date(df[c]) for c in cols}), bool(cols)


def op_map(df):
    c = pick('対象の列', cols_of(df)[2], key='map_col')
    if c is None:
        return None, False
    v = df[c].dropna().astype('string').value_counts()
    st.caption('「新しい値」を書き換えると、その値に統一します（例: 男・M → 男性）')
    ed = st.data_editor(pd.DataFrame({'今の値': v.index.astype(str), '件数': v.values, '新しい値': v.index.astype(str)}), disabled=['今の値', '件数'], hide_index=True, key=f'map:{c}_{len(S.history)}')
    m = {a: b for a, b in zip(ed['今の値'], ed['新しい値']) if a != b}

    def run():
        s = df[c].astype('string')
        return df.assign(**{c: s.map(lambda x: m.get(x, x), na_action='ignore').astype(object)})
    return run, bool(m)


def op_keyword(df):
    c = pick('調べる列', [c for c in df if not pt.is_numeric_dtype(df[c]) and not pt.is_datetime64_any_dtype(df[c])], key='kw_col')
    if c is None:
        return None, False
    rules = st.text_area('ルール（1行に「分類名: キーワード, キーワード」。上の行が優先）', placeholder='カレー: カレー\n媒体: 求人媒体, 人材紹介')
    other = st.text_input('どれにも当てはまらないとき', 'その他')
    new = st.text_input('新しい列の名前', f'{c}_分類')
    rs = [(k.strip(), [w.strip() for w in re.split('[,、]', v) if w.strip()]) for k, v in (re.split('[:：]', ln, maxsplit=1) for ln in rules.splitlines() if re.search('[:：]', ln))]

    def run():
        s = df[c].astype('string')
        return df.assign(**{new: s.map(lambda x: next((k for k, ws in rs if any(w in x for w in ws)), other), na_action='ignore').astype(object)})
    return run, bool(rs and new)


def op_dup(df):
    sub = st.multiselect('重複とみなす列（空なら全列が同じ行）', list(df.columns))
    keep = st.radio('残す行', ['最初', '最後'], horizontal=True)
    n = int(df.duplicated(subset=sub or None).sum())
    st.write(f'削除される行: **{n:,}行**')
    return lambda: df.drop_duplicates(subset=sub or None, keep='first' if keep == '最初' else 'last'), n > 0


def op_out(df):
    num = cols_of(df)[0]
    c = pick('対象の列', num, key='out_col')
    if c is None:
        return None, False
    q1, q3 = df[c].quantile([.25, .75])
    lo0, hi0 = float(q1 - 1.5 * (q3 - q1)), float(q3 + 1.5 * (q3 - q1))
    a, b = st.columns(2)
    lo = a.number_input('下限（初期値はIQR法）', value=round(lo0, 3), key=f'lo:{c}')
    hi = b.number_input('上限（初期値はIQR法）', value=round(hi0, 3), key=f'hi:{c}')
    out = (df[c] < lo) | (df[c] > hi)
    st.write(f'範囲の外: **{int(out.sum()):,}件**　今の最小 {df[c].min():g}／最大 {df[c].max():g}')
    st.caption('外れ値がまちがいとは限りません。本当にありえる値なら残してください。')
    how = st.radio('処理', ['欠損にする', '上限・下限の値に置き換える', '行を削除'], horizontal=True)

    def run():
        if how == '行を削除':
            return df[~out]
        return df.assign(**{c: df[c].mask(out) if how == '欠損にする' else df[c].clip(lo, hi)})
    return run, bool(out.any())


def op_na(df):
    miss = [c for c in df if df[c].isna().any()]
    if not miss:
        st.success('欠損はありません')
        return None, False
    show(pd.DataFrame({'列': miss, '欠損数': [int(df[c].isna().sum()) for c in miss], '割合(%)': [round(df[c].isna().mean() * 100, 1) for c in miss]}), hide_index=True)
    cols = st.multiselect('対象の列', miss)
    how = st.selectbox('方法', ['中央値で埋める（数値）', '平均で埋める（数値）', '0で埋める（数値）', '最頻値で埋める', '決めた文字で埋める（文字）', '行を削除'])
    word = st.text_input('埋める文字', '不明') if '文字で' in how else ''
    st.caption('「まだ面接していない」のように理由のある空欄は、埋めずに残すのが安全です。')
    if '（数値）' in how and any(not pt.is_numeric_dtype(df[c]) for c in cols):
        st.warning('数値ではない列は変わりません')
    if '（文字）' in how and any(pt.is_numeric_dtype(df[c]) or pt.is_datetime64_any_dtype(df[c]) for c in cols):
        st.warning('数値・日付の列は変わりません')

    def run():
        if how == '行を削除':
            return df.dropna(subset=cols)
        out = df.copy()
        for c in cols:
            s, isn = out[c], pt.is_numeric_dtype(out[c])
            if '（数値）' in how and isn:
                out[c] = s.fillna(s.median() if '中央' in how else s.mean() if '平均' in how else 0)
            elif '最頻' in how and s.notna().any():
                out[c] = s.fillna(s.mode().iloc[0])
            elif '（文字）' in how and not isn and not pt.is_datetime64_any_dtype(s):
                out[c] = s.astype(object).where(s.notna(), word)
        return out
    return run, bool(cols)


def op_parts(df):
    c = pick('日付の列', cols_of(df)[1], key='part_col')
    if c is None:
        return None, False
    parts = st.multiselect('作る列', ['年', '月', '日', '時', '曜日', '土日', '年月'], default=['年月', '曜日'])

    def run():
        d = to_date(df[c])
        f = {'年': lambda: d.dt.year.astype('Int64'), '月': lambda: d.dt.month.astype('Int64'), '日': lambda: d.dt.day.astype('Int64'), '時': lambda: d.dt.hour.astype('Int64'),
             '曜日': lambda: d.dt.dayofweek.map(dict(enumerate('月火水木金土日'))), '土日': lambda: (d.dt.dayofweek >= 5).astype(int).where(d.notna()).astype('Int64'), '年月': lambda: d.dt.strftime('%Y-%m')}
        return df.assign(**{f'{c}_{p}': f[p]() for p in parts})
    return run, bool(parts)


def op_bin(df):
    c = pick('数値の列', cols_of(df)[0], key='bin_col')
    if c is None:
        return None, False
    e = st.text_input('区切りの数字（カンマ区切り）', placeholder='例: 30, 40, 50', key=f'bin:{c}')
    try:
        edges = sorted({float(x) for x in e.split(',') if x.strip()})
    except ValueError:
        st.error('数字をカンマ区切りで入れてください')
        return None, False
    if not edges:
        return None, False
    g = [f'{x:g}' for x in edges]
    labels = [f'{g[0]}未満'] + [f'{a}以上{b}未満' for a, b in zip(g, g[1:])] + [f'{g[-1]}以上']
    st.caption('できる区分: ' + '／'.join(labels))
    return lambda: df.assign(**{f'{c}_区分': pd.cut(df[c], [-np.inf] + edges + [np.inf], labels=labels, right=False).astype(object)}), True


def op_flag(df):
    c = pick('対象の列', cols_of(df)[2], ['ステータス', '結果'], key='flag_col')
    if c is None:
        return None, False
    v = st.multiselect('1にする値（それ以外は0、欠損は欠損のまま）', values_of(df[c]), key=f'flag:{c}')
    new = st.text_input('新しい列の名前', f'{c}_フラグ')
    return lambda: df.assign(**{new: hit(df[c], v).where(df[c].notna()).astype('Int64')}), bool(v and new)


def op_calc(df):
    num = cols_of(df)[0]
    if not num:
        st.info('数値の列がありません')
        return None, False
    a, o, b = st.columns([3, 1, 3])
    x = a.selectbox('列A', num)
    op = o.selectbox('計算', ['÷', '×', '＋', '−'])
    y = b.selectbox('列B', num, index=min(1, len(num) - 1))
    new = st.text_input('新しい列の名前', f'{x}{op}{y}')
    f = {'÷': lambda: df[x] / df[y].replace(0, np.nan), '×': lambda: df[x] * df[y], '＋': lambda: df[x] + df[y], '−': lambda: df[x] - df[y]}
    return lambda: df.assign(**{new: f[op]()}), bool(new)


def op_cols(df):
    drop = st.multiselect('削除する列', list(df.columns))
    ed = st.data_editor(pd.DataFrame({'今の名前': [c for c in df if c not in drop], '新しい名前': [c for c in df if c not in drop]}), disabled=['今の名前'], hide_index=True, key=f'ren_{len(S.history)}_{len(drop)}')
    ren = {a: str(b).strip() for a, b in zip(ed['今の名前'], ed['新しい名前']) if b and a != b}
    names = [ren.get(c, c) for c in df if c not in drop]
    if len(set(names)) < len(names):
        st.error('同じ名前の列ができてしまいます')
        return None, False
    return lambda: df.drop(columns=drop).rename(columns=ren), bool((drop or ren) and names)


OPS = {'文字を整える': op_text, '数値に変換': op_num, '日付に変換': op_date, '表記ゆれを統一': op_map, 'キーワードで分類': op_keyword, '重複を削除': op_dup,
       '外れ値を処理': op_out, '欠損を処理': op_na, '日付から年・月・曜日を作る': op_parts, '数値を区分に分ける': op_bin, '0/1フラグを作る': op_flag, '列どうしの計算': op_calc, '列の削除・名前変更': op_cols}


def page_prep(df):
    st.caption('おすすめの順番: 文字を整える → 数値・日付に変換 → 重複 → 外れ値 → 欠損。直した表は、ほかの処理にもそのまま使われます。')
    if S.get('prep_msg'):
        st.success(S.pop('prep_msg'))
    name = st.selectbox('操作', list(OPS))
    with st.container(border=True):
        run, ready = OPS[name](df)
        if st.button('適用する', type='primary', disabled=not ready):
            new = run()
            if new.empty:
                st.error('1行も残らないため、適用しませんでした')
                st.stop()
            na = int(new.isna().sum().sum()) - int(df.isna().sum().sum())
            S.prep_msg = f'「{name}」を適用しました（{len(df):,}行{df.shape[1]}列 → {len(new):,}行{new.shape[1]}列、欠損 {na:+,}）'
            set_df(new, name)
            st.rerun()
    if S.history:
        st.write('適用した操作: ' + ' → '.join(h[0] for h in S.history))
        if st.button('↩️ 1つ前に戻す'):
            label, S.df = S.history.pop()
            S.prep_msg = f'「{label}」を取り消しました'
            st.rerun()
    show(df.head(100))
    download(df, 'cleaned_data.csv', '今の表をCSVで保存')


# ---------- 3. 表の結合 ----------
def page_join(df):
    up = st.file_uploader('結合する表（CSV・Excel）', type=['csv', 'xlsx'], key='join_up')
    need(up, '2つ目の表を選んでください')
    try:
        r = read_table(up.getvalue(), up.name)
    except Exception as e:
        st.error(f'読み込めませんでした: {e}')
        return
    r.columns = [str(c).strip() for c in r.columns]
    how = st.radio('つなぎ方', ['横につなぐ（IDなどが同じ行）', '縦に積み重ねる（同じ形の表）'])
    if how.startswith('縦'):
        only = set(df) ^ set(r)
        if only:
            st.warning(f'片方にしかない列は欠損になります: {"、".join(map(str, only))}')
        new = pd.concat([df, r], ignore_index=True)
    else:
        both = [c for c in df if c in r.columns]
        a, b = st.columns(2)
        with a:
            lk = pick('今の表のキー', df.columns, both, key='jl')
        with b:
            rk = pick('2つ目の表のキー', r.columns, [lk], key='jr')
        norm = lambda s: (s.astype('Int64') if pt.is_float_dtype(s) and (s.dropna() % 1 == 0).all() else s).astype('string').str.strip()
        L, R = df.assign(_k=norm(df[lk])), r.assign(_k=norm(r[rk])).dropna(subset=['_k'])
        dup = int(R['_k'].duplicated().sum())
        if dup:
            st.warning(f'2つ目の表のキーに重複が {dup:,}件あります。このまま結合すると行が増えます。')
            if st.checkbox('重複は最初の1行だけ使う', value=True):
                R = R.drop_duplicates('_k')
        st.write(f'キーが見つかった行: **{L["_k"].isin(R["_k"]).mean():.1%}**')
        keep = st.checkbox('見つからない行も残す', value=True)
        new = L.merge(R.drop(columns=[rk]) if rk == lk else R, on='_k', how='left' if keep else 'inner', suffixes=('', '_2')).drop(columns='_k')
    st.write(f'結果: {len(df):,}行 → **{len(new):,}行・{new.shape[1]}列**')
    show(new.head(50))
    if st.button('この表を使う', type='primary', disabled=new.empty):
        set_df(new, '表の結合')
        st.success('結合した表に切り替えました。「前処理」で1つ前に戻せます。')


# ---------- 4. 集計 ----------
def page_agg(df):
    num, date, cat = cols_of(df)
    kind = st.radio('集計の種類', ['グループ別', 'クロス集計', '割合（発生率）', '期間ごとの推移'], horizontal=True)
    if kind == 'グループ別':
        need(cat, 'グループに使える列がありません')
        g = st.multiselect('グループの列', cat, default=cat[:1])
        need(g, 'グループの列を選んでください')
        v = st.selectbox('集計する数値', ['（件数だけ）'] + num, index=1 if num else 0)
        k = df.groupby(g, observed=True, dropna=False)
        t = k.size().to_frame('件数')
        if v in num:
            t = t.join(k[v].agg(['sum', 'mean', 'median', 'min', 'max']).round(2).set_axis(['合計', '平均', '中央値', '最小', '最大'], axis=1))
        t['件数の構成比(%)'] = (t['件数'] / len(df) * 100).round(1)
        t = t.sort_values('件数', ascending=False).reset_index()
    elif kind == 'クロス集計':
        need(len(cat) > 1, 'カテゴリの列が2つ以上必要です')
        a, b = st.columns(2)
        r = a.selectbox('行', cat)
        c = b.selectbox('列', [x for x in cat if x != r])
        m = st.selectbox('表示', ['件数', '行ごとの割合(%)'] + [f'{n} の平均' for n in num])
        if m.endswith('の平均'):
            t = df.pivot_table(index=r, columns=c, values=m[:-4], aggfunc='mean', observed=True).round(2)
        else:
            t = pd.crosstab(df[r], df[c], normalize='index' if '割合' in m else False, margins='割合' not in m, margins_name='合計')
            t = (t * 100).round(1) if '割合' in m else t
        t.columns = [str(x) for x in t.columns]
        t = t.reset_index()
    elif kind == '割合（発生率）':
        need(len(cat) > 1, 'カテゴリの列が2つ以上必要です')
        y = pick('結果の列', cat, ['ステータス', '結果', 'status', 'flag', '合否'], key='rate_y')
        pos = st.multiselect('数える値', values_of(df[y]), default=[v for v in values_of(df[y]) if v in ('入社', '1', 'True')][:1], key=f'rate:{y}')
        g = pick('グループの列', [c for c in cat if c != y], ['経路', 'group'], key='rate_g')
        need(pos, '数える値を選んでください')
        d = df.dropna(subset=[y])
        t = hit(d[y], pos).groupby(d[g], dropna=False, observed=True).agg(['size', 'sum']).set_axis(['件数', '該当数'], axis=1)
        t['割合(%)'] = (t['該当数'] / t['件数'] * 100).round(1)
        t = t.sort_values('割合(%)', ascending=False).reset_index()
        st.write(f'全体: **{hit(d[y], pos).mean():.1%}**（{hit(d[y], pos).sum():,} / {len(d):,}）')
        if (t['件数'] < 30).any():
            st.caption('件数が30未満のグループは、割合が偶然で大きく動きます。')
        p = t.assign(**{g: t[g].astype('string').fillna('（欠損）')})
        chart(alt.Chart(p).mark_bar(color=BLUE).encode(x=alt.X(**F('割合(%)', 'quantitative')), y=alt.Y(**F(g, 'nominal', sort='-x')), tooltip=[alt.Tooltip(**F(c, 'nominal')) for c in p]), max(160, 34 * len(p)))
    else:
        need(date, '日付の列がありません')
        c = pick('日付の列', date, key='ts_d')
        per = st.radio('単位', ['日', '週', '月'], index=2, horizontal=True)
        v = st.selectbox('値', ['件数'] + [f'{n} の合計' for n in num] + [f'{n} の平均' for n in num])
        d = to_date(df[c])
        p = d.dt.to_period({'日': 'D', '週': 'W', '月': 'M'}[per]).dt.start_time
        n = v[:-4]
        s = p.value_counts().sort_index() if v == '件数' else df[n].groupby(p).agg('sum' if v.endswith('合計') else 'mean')
        need(len(s), '集計できる日付がありません')
        full = pd.date_range(s.index.min(), s.index.max(), freq={'日': 'D', '週': 'W-MON', '月': 'MS'}[per])
        s = s.reindex(full) if v.endswith('平均') else s.reindex(full, fill_value=0)
        t = pd.DataFrame({'期間': s.index, '値': s.values})
        chart(alt.Chart(t).mark_line(point=True, color=BLUE).encode(x=alt.X('期間:T', title=None), y=alt.Y('値:Q', title=v), tooltip=['期間:T', '値:Q']))
        t['前期比(%)'] = (t['値'].pct_change(fill_method=None) * 100).replace([np.inf, -np.inf], np.nan).round(1)
        t['期間'] = t['期間'].dt.strftime('%Y-%m' if per == '月' else '%Y-%m-%d')
        st.caption('最初と最後の期間は、途中までのデータだと小さく出ることがあります。')
    show(t, hide_index=True)
    download(t, 'summary.csv')


# ---------- 5. グラフ・相関 ----------
def page_plot(df):
    num, date, cat = cols_of(df)
    need(num, '数値の列がありません。「1,200円」のような列は、前処理の「数値に変換」で直せます。')
    kind = st.radio('グラフ', ['ヒストグラム', '箱ひげ図', '棒グラフ', '散布図', '相関'], horizontal=True)
    if kind == '相関':
        use = st.multiselect('列', num, default=[c for c in num if not is_id_like(df[c])][:10])
        need(len(use) > 1, '列を2つ以上選んでください')
        m = df[use].corr(numeric_only=True, min_periods=3)
        L = [{'列A': a, '列B': b, '相関': m.loc[a, b]} for a in use for b in use]
        base = alt.Chart(pd.DataFrame(L)).encode(x=alt.X('列A:N', title=None, sort=use), y=alt.Y('列B:N', title=None, sort=use))
        chart(base.mark_rect().encode(color=alt.Color('相関:Q', scale=alt.Scale(domain=[-1, 0, 1], range=[BLUE, '#F3F4F6', ORANGE], interpolate='rgb')))
              + base.mark_text().encode(text=alt.Text('相関:Q', format='.2f'), color=alt.value('#111827')), max(240, 50 * len(use)))
        t = pd.DataFrame([{'列A': a, '列B': b, '相関': m.loc[a, b]} for i, a in enumerate(use) for b in use[i + 1:]]).dropna()
        show(t.reindex(t['相関'].abs().sort_values(ascending=False).index).round(3), hide_index=True)
        st.caption('相関があっても、片方がもう片方の原因とは限りません。')
        return
    y = st.selectbox('数値の列', num)
    if kind == 'ヒストグラム':
        s = df[y].dropna()
        need(len(s), 'データがありません')
        h, e = np.histogram(s, bins=st.slider('棒の数', 5, 60, 20))
        chart(alt.Chart(pd.DataFrame({'a': e[:-1], 'b': e[1:], '件数': h})).mark_bar(color=BLUE).encode(x=alt.X('a:Q', bin='binned', title=y, scale=alt.Scale(zero=False)), x2='b:Q', y='件数:Q', tooltip=[alt.Tooltip('a:Q', title='以上'), alt.Tooltip('b:Q', title='未満'), '件数:Q']))
        st.write(f'平均 **{s.mean():,.2f}**／中央値 **{s.median():,.2f}**／標準偏差 {s.std():,.2f}')
    elif kind == '散布図':
        need(len(num) > 1, '数値の列が2つ以上必要です')
        x = st.selectbox('横軸', [c for c in num if c != y])
        d = df[[x, y]].dropna()
        need(len(d) > 2, 'データが足りません')
        p = d.sample(min(3000, len(d)), random_state=SEED)
        base = alt.Chart(p).encode(x=alt.X(**F(x, 'quantitative', scale=alt.Scale(zero=False))), y=alt.Y(**F(y, 'quantitative', scale=alt.Scale(zero=False))))
        chart(base.mark_circle(color=BLUE, opacity=.45, size=45))
        st.write(f'相関係数 **{d[x].corr(d[y]):.3f}**／順位相関 {d[x].corr(d[y], method="spearman"):.3f}（{len(d):,}件）')
    else:
        need(cat, 'グループに使える列がありません')
        gs = [c for c in cat if c != y]
        need(gs, 'グループに使える列がありません')
        g = st.selectbox('グループの列', gs)
        d = df[[g, y]].dropna()
        need(len(d), 'データがありません')
        d[g] = d[g].astype(str)
        k = d.groupby(g)[y]
        if kind == '箱ひげ図':
            t = k.describe()[['min', '25%', '50%', '75%', 'max', 'count']].reset_index()
            iqr = t['75%'] - t['25%']
            w = d.merge(t.assign(lo=t['25%'] - 1.5 * iqr, hi=t['75%'] + 1.5 * iqr)[[g, 'lo', 'hi']], on=g)
            ins = (w[y] >= w['lo']) & (w[y] <= w['hi'])
            t = t.merge(w[ins].groupby(g)[y].agg(wlo='min', whi='max').reset_index(), on=g, how='left')
            b = alt.Chart(t).encode(y=alt.Y(**F(g, 'nominal')))
            ov = w[~ins]
            ov = ov.sample(min(1000, len(ov)), random_state=SEED)
            chart(b.mark_rule(color='#6B7280').encode(x=alt.X('wlo:Q', title=y), x2='whi:Q') + b.mark_bar(color=BLUE, size=18).encode(x='25%:Q', x2='75%:Q')
                  + b.mark_tick(color='white', thickness=3, size=18).encode(x='50%:Q')
                  + alt.Chart(ov).mark_circle(color=ORANGE, size=22).encode(y=alt.Y(**F(g, 'nominal')), x=alt.X(**F(y, 'quantitative'))), max(180, 40 * len(t)))
            st.caption('箱＝真ん中の半分のデータ、白い線＝中央値、オレンジの点＝外れ値の候補')
            show(t[[g, 'count', 'min', '25%', '50%', '75%', 'max']].set_axis([g, '件数', '最小', '25%', '中央値', '75%', '最大'], axis=1).round(2), hide_index=True)
        else:
            f = st.radio('集計', ['平均', '合計', '中央値'], horizontal=True)
            t = k.agg({'平均': 'mean', '合計': 'sum', '中央値': 'median'}[f]).reset_index(name='値')
            chart(alt.Chart(t).mark_bar(color=BLUE).encode(x=alt.X('値:Q', title=f'{y} の{f}'), y=alt.Y(**F(g, 'nominal', sort='-x')), tooltip=[alt.Tooltip('値:Q', format=',.2f')]), max(160, 34 * len(t)))


# ---------- 6. A/Bテスト ----------
def page_ab(df):
    from statsmodels.stats.power import NormalIndPower
    from statsmodels.stats.proportion import confint_proportions_2indep, proportion_effectsize
    num, date, cat = cols_of(df)
    t1, t2 = st.tabs(['結果を判定する', '必要な人数を計算する'])
    with t2:
        a, b = st.columns(2)
        base = a.number_input('今の率（%）', .1, 99.0, 20.0)
        up = b.number_input('見つけたい差（ポイント）', .1, 50.0, 5.0)
        if base + up < 100:
            n = int(np.ceil(NormalIndPower().solve_power(proportion_effectsize((base + up) / 100, base / 100), alpha=ALPHA, power=.8)))
            st.metric('1グループに必要な人数', f'{n:,}人', help='本当に差があるとき、80%の確率で見つけられる人数')
        else:
            st.error('足した率が100%を超えています')
    with t1:
        g = pick('グループの列', [c for c in cat if df[c].nunique() > 1], ['group', 'グループ', 'variant', '経路'], key='ab_g')
        if g is None:
            st.info('グループの列がありません')
            return
        v = values_of(df[g])
        a, b = st.columns(2)
        A = a.selectbox('A（基準）', v, index=v.index('A') if 'A' in v else 0, key=f'A:{g}')
        rest = [x for x in v if x != A]
        B = b.selectbox('B（比べる方）', rest, index=rest.index('B') if 'B' in rest else 0, key=f'B:{g}')
        kind = st.radio('比べるもの', ['率（入社・購入など）', '平均（金額・時間など）'], horizontal=True)
        gs = df[g].astype('string').str.strip()
        if kind.startswith('率'):
            y = pick('結果の列', [c for c in cat if c != g], ['ステータス', 'flag', '結果', '購入', 'cv'], key='ab_y')
            if y is None:
                st.info('結果の列がありません')
                return
            vals = values_of(df[y])
            pos = st.multiselect('成功とみなす値', vals, default=[x for x in vals if x in ('入社', '1', 'True', '1.0')][:1], key=f'pos:{y}')
            need(pos, '成功とみなす値を選んでください')
            d = df[y].notna()
            z = hit(df[y], pos)
            sa, sb = z[(gs == A) & d], z[(gs == B) & d]
            na, nb, xa, xb = len(sa), len(sb), int(sa.sum()), int(sb.sum())
            need(na > 1 and nb > 1, 'どちらかのグループのデータが足りません')
            tab = np.array([[xa, na - xa], [xb, nb - xb]])
            if tab.sum(0).min() == 0:
                st.warning('全員が同じ結果なので、比べられません')
                return
            small = stats.contingency.expected_freq(tab).min() < 5
            p = stats.fisher_exact(tab)[1] if small else stats.chi2_contingency(tab, correction=False)[1]
            lo, hi = confint_proportions_2indep(xb, nb, xa, na, method='newcomb', alpha=ALPHA)
            diff, unit, k = xb / nb - xa / na, 'ポイント', 100
            tbl = pd.DataFrame({'グループ': [f'A: {A}', f'B: {B}'], '件数': [na, nb], '成功数': [xa, xb], '率(%)': [round(xa / na * 100, 2), round(xb / nb * 100, 2)]})
            method = 'Fisherの正確検定（件数が少ないため）' if small else 'カイ二乗検定'
        else:
            y = pick('数値の列', num, ['金額', 'amount', '時間'], key='ab_n')
            if y is None:
                st.info('数値の列がありません')
                return
            sa, sb = df[y][gs == A].dropna().astype(float), df[y][gs == B].dropna().astype(float)
            na, nb = len(sa), len(sb)
            need(na > 1 and nb > 1, 'どちらかのグループのデータが足りません')
            if sa.std() == 0 and sb.std() == 0:
                st.warning('値のばらつきがないので、検定できません')
                return
            r = stats.ttest_ind(sb, sa, equal_var=False)
            ci = r.confidence_interval(1 - ALPHA)
            p, lo, hi, diff, unit, k = r.pvalue, ci.low, ci.high, sb.mean() - sa.mean(), '', 1
            tbl = pd.DataFrame({'グループ': [f'A: {A}', f'B: {B}'], '件数': [na, nb], '平均': [sa.mean(), sb.mean()], '中央値': [sa.median(), sb.median()], '標準偏差': [sa.std(), sb.std()]}).round(2)
            method = 'Welchのt検定'
        show(tbl, hide_index=True)
        metrics([('差（B − A）', f'{diff * k:+,.2f}{unit}'), ('p値', f'{p:.4f}' if p >= .0001 else '0.0001未満')])
        rng = f'{lo * k:+,.2f} 〜 {hi * k:+,.2f}{unit}'
        if p < ALPHA:
            st.success(f'差があると言えます。差の大きさは {1 - ALPHA:.0%}信頼区間で {rng} です。')
        else:
            st.warning(f'差があるとは言い切れません。{1 - ALPHA:.0%}信頼区間は {rng} です。「差がない」と証明されたわけではありません。')
        e = alt.Chart(pd.DataFrame({'lo': [lo * k], 'hi': [hi * k], 'd': [diff * k]}))
        chart(e.mark_rule(color=BLUE, size=4).encode(x=alt.X('lo:Q', title=f'差（B − A）{unit}'), x2='hi:Q') + e.mark_circle(color=BLUE, size=160, opacity=1).encode(x='d:Q')
              + alt.Chart(pd.DataFrame({'x': [0]})).mark_rule(color=ORANGE, strokeDash=[5, 4]).encode(x='x:Q'), 90)
        st.caption(f'使った検定: {method}。グループをランダムに分けていないデータでは、差があっても施策の効果とは言えません。')
        srm = stats.chisquare([na, nb]).pvalue
        if srm < .001:
            st.caption(f'⚠ 人数が {na:,} 対 {nb:,} です。半々に分けた実験なら、割り振りに問題がないか確認してください。')


# ---------- 7. 課題発見 ----------
def page_issue(df):
    num, date, cat = cols_of(df)
    kind = st.radio('分析', ['率の変化の原因（KPI分解）', '月別の成果（コホート）', '段階ごとの通過率（ファネル）'], horizontal=True)
    if kind.startswith('段階'):
        st.caption('列に値が入っていれば「その段階に進んだ」と数えます。進む順に選んでください。')
        steps = st.multiselect('段階の列（進む順）', list(df.columns), default=date if len(date) > 1 else [])
        need(len(steps) > 1, '段階の列を2つ以上選んでください')
        f = df[steps].notna()
        cum = f.astype(int).cumprod(axis=1).astype(bool)
        n = cum.sum()
        t = pd.DataFrame({'段階': steps, '人数': n.values, '前の段階からの通過率(%)': (n / n.shift()).mul(100).round(1).values, '最初からの到達率(%)': (n / n.iloc[0] * 100).round(1).values})
        skip = int((f & ~cum).any(axis=1).sum())
        if skip:
            st.warning(f'前の段階が空なのに先の段階に値がある行が {skip:,}行あります。空になった段階で止まったものとして数えています。')
        chart(alt.Chart(t).mark_bar(color=BLUE).encode(x='人数:Q', y=alt.Y('段階:N', sort=steps, title=None), tooltip=list(t.columns)), 46 * len(t) + 40)
        show(t, hide_index=True)
        w = t.iloc[1:].dropna()
        if len(w):
            w = w.loc[w['前の段階からの通過率(%)'].idxmin()]
            st.info(f'通過率が一番低いのは「{w["段階"]}」に進むところ（{w["前の段階からの通過率(%)"]}%）です。')
        return
    need(date and cat, '日付の列とカテゴリの列が必要です')
    c = pick('日付の列', date, ['応募', '登録'], key='is_d')
    y = pick('結果の列', cat, ['ステータス', '結果', 'flag'], key='is_y')
    vals = values_of(df[y])
    pos = st.multiselect('成果とみなす値', vals, default=[v for v in vals if v in ('入社', '1', 'True')][:1], key=f'is:{y}')
    need(pos, '成果とみなす値を選んでください')
    d = pd.DataFrame({'d': to_date(df[c]), 'h': hit(df[y], pos)}).loc[df[y].notna()]
    d = d.dropna(subset=['d'])
    need(len(d) > 1, '使える行がありません')
    if kind.startswith('月別'):
        t = d.groupby(d['d'].dt.strftime('%Y-%m'))['h'].agg(['size', 'sum']).set_axis(['件数', '成果数'], axis=1).rename_axis('月').reset_index()
        t['率(%)'] = (t['成果数'] / t['件数'] * 100).round(1)
        chart(alt.Chart(t).mark_line(point=True, color=BLUE).encode(x=alt.X('月:N', title=None), y=alt.Y('率(%):Q', scale=alt.Scale(domainMin=0)), tooltip=list(t.columns)))
        show(t, hide_index=True)
        st.caption('新しい月は、まだ結果が出ていない人が多いと低く出ます。')
        return
    seg = pick('原因を調べる軸', [x for x in cat if x != y], ['経路', '職種'], key='is_s')
    if seg is None:
        st.info('軸に使えるカテゴリの列がありません')
        return
    mn, mx = d['d'].min().date(), d['d'].max().date()
    need(mn < mx, '日付が1日分しかありません')
    cut = st.date_input('後半の始まりの日', value=mn + (mx - mn) / 2, min_value=mn, max_value=mx, key=f'cut:{c}')
    d['s'] = df[seg].astype('string').fillna('（欠損）')
    d['p'] = np.where(d['d'] >= pd.Timestamp(cut), 'B', 'A')
    need(d['p'].nunique() == 2, '前半か後半のデータがありません。日付を変えてください')
    g = d.groupby(['s', 'p'])['h'].agg(['size', 'sum']).unstack(fill_value=0)
    nA, nB, hA, hB = g['size']['A'], g['size']['B'], g['sum']['A'], g['sum']['B']
    RA, RB = hA.sum() / nA.sum(), hB.sum() / nB.sum()
    # 片方の期間に1件も無い区分は、もう片方の率で補う（構成の変化だけの影響とみなす）
    rA, rB = (hA / nA.replace(0, np.nan)), (hB / nB.replace(0, np.nan))
    rA, rB = rA.fillna(rB), rB.fillna(rA)
    wA, wB = nA / nA.sum(), nB / nB.sum()
    rate = (rB - rA) * (wA + wB) / 2 * 100
    mix = (wB - wA) * ((rA + rB) / 2 - (RA + RB) / 2) * 100
    metrics([('前半の率', f'{RA:.1%}'), ('後半の率', f'{RB:.1%}', f'{(RB - RA) * 100:+.2f}ポイント')])
    t = pd.DataFrame({'件数（前半）': nA, '件数（後半）': nB, '率 前半(%)': (hA / nA.replace(0, np.nan) * 100).round(1), '率 後半(%)': (hB / nB.replace(0, np.nan) * 100).round(1),
                      '率が変わった影響': rate.round(2), '構成が変わった影響': mix.round(2), '影響の合計': (rate + mix).round(2)}).rename_axis(seg)
    t = t.reindex(t['影響の合計'].abs().sort_values(ascending=False).index).reset_index()
    m = t.melt(id_vars=[seg], value_vars=['率が変わった影響', '構成が変わった影響'], var_name='内訳', value_name='影響')
    chart(alt.Chart(m).mark_bar().encode(x=alt.X('影響:Q', title='全体の率への影響（ポイント）'), y=alt.Y(**F(seg, 'nominal', sort=t[seg].tolist())), color=alt.Color('内訳:N', scale=alt.Scale(range=[ORANGE, BLUE]), legend=alt.Legend(orient='top', title=None))), max(180, 36 * len(t) + 50))
    show(t, hide_index=True)
    st.caption('影響をすべて足すと、全体の率の変化と一致します。件数の少ない区分は偶然の動きも含みます。')


# ---------- 8. 差の差 ----------
def page_did(df):
    import statsmodels.formula.api as smf
    num, date, cat = cols_of(df)
    need(date and cat, '日付の列とカテゴリの列が必要です')
    st.caption('施策を受けたグループの前後の変化から、受けていないグループの前後の変化を引いて、施策の効果を測ります。')
    g = pick('グループの列', cat, ['経路', 'group', '拠点', '店舗'], key='did_g')
    tv = st.multiselect('施策を受けたグループ', values_of(df[g]), key=f'did:{g}')
    need(tv, '施策を受けたグループを選んでください')
    c = pick('日付の列', date, ['応募', '登録'], key='did_d')
    d = pd.DataFrame({'d': to_date(df[c]), 'g': df[g]})
    need(d['d'].notna().sum() > 1, '使える日付がありません')
    mn, mx = d['d'].min().date(), d['d'].max().date()
    cut = st.date_input('施策を始めた日', value=mn + (mx - mn) / 2, min_value=mn, max_value=mx, key=f'dcut:{c}')
    opts = num + [x for x in cat if x != g and x not in num]
    y = pick('効果を見る列', opts, ['ステータス', '結果', '売上'], key='did_y')
    if y is None:
        st.info('効果を見る列がありません')
        return
    if y in num:
        d['y'], k, unit = df[y].astype(float), 1, ''
    else:
        vals = values_of(df[y])
        pos = st.multiselect('成果とみなす値', vals, default=[v for v in vals if v in ('入社', '1', 'True')][:1], key=f'didp:{y}')
        need(pos, '成果とみなす値を選んでください')
        d['y'], k, unit = hit(df[y], pos).where(df[y].notna()).astype(float) * 100, 1, 'ポイント'
    d = d.dropna()
    d['treat'] = hit(d['g'], tv)
    d['post'] = (d['d'] >= pd.Timestamp(cut)).astype(int)
    size = d.groupby(['treat', 'post']).size()
    need(len(size) == 4 and size.min() > 1, '「施策あり・なし」×「前・後」のどれかにデータがありません。設定を変えてください')
    m = d.groupby(['treat', 'post'])['y'].mean().unstack().set_axis(['前', '後'], axis=1)
    m.index = ['施策なし', '施策あり']
    m['変化'] = m['後'] - m['前']
    show(m.round(2))
    r = smf.ols('y ~ treat * post', d).fit(cov_type='HC1')
    e, p = r.params['treat:post'], r.pvalues['treat:post']
    lo, hi = r.conf_int(ALPHA).loc['treat:post']
    metrics([('施策の効果（差の差）', f'{e:+,.2f}{unit}'), ('p値', f'{p:.4f}' if p >= .0001 else '0.0001未満')])
    (st.success if p < ALPHA else st.warning)((f'効果があったと考えられます。' if p < ALPHA else '効果があったとは言い切れません。') + f'{1 - ALPHA:.0%}信頼区間は {lo:+,.2f} 〜 {hi:+,.2f}{unit} です。')
    q = d.assign(月=d['d'].dt.to_period('M').dt.start_time, グループ=np.where(d['treat'] == 1, '施策あり', '施策なし')).groupby(['月', 'グループ'])['y'].mean().reset_index()
    chart(alt.Chart(q).mark_line(point=True).encode(x=alt.X('月:T', title=None), y=alt.Y('y:Q', title=f'{y} の平均' if y in num else '率(%)', scale=alt.Scale(zero=False)), color=alt.Color('グループ:N', scale=alt.Scale(domain=['施策あり', '施策なし'], range=[ORANGE, BLUE]), legend=alt.Legend(orient='top', title=None)))
          + alt.Chart(pd.DataFrame({'x': [pd.Timestamp(cut)]})).mark_rule(strokeDash=[5, 4], color='#6B7280').encode(x='x:T'))
    st.caption('点線が施策の開始日です。開始前の2本の線が同じような動きでなければ、この結果は信用できません。')


# ---------- 9. 機械学習 ----------
def date_features(X, dates):
    X = X.copy()
    for c in dates:
        d = to_date(X.pop(c))
        X[f'{c}_月'], X[f'{c}_曜日'], X[f'{c}_時'] = d.dt.month, d.dt.dayofweek, d.dt.hour
    return X


def prep_x(df, num, cat, dates):
    X = pd.DataFrame(index=df.index)
    for c in num:
        X[c] = pd.to_numeric(df[c], errors='coerce').astype(float)
    for c in cat:
        s = df[c].astype('string').str.strip()
        X[c] = s.astype(object).where(s.notna(), '（欠損）')
    return date_features(X.join(df[dates]), dates) if dates else X


def page_ml(df):
    from sklearn.compose import ColumnTransformer
    from sklearn.dummy import DummyClassifier, DummyRegressor
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.inspection import permutation_importance
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_absolute_error, r2_score, roc_auc_score, root_mean_squared_error
    from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    num, date, cat = cols_of(df)
    y = pick('予測したい列', [c for c in df if c in num or c in cat], ['ステータス', '売上', 'price', 'target', '結果'], key='ml_y')
    if y is None:
        st.info('予測できる列がありません')
        return
    auto = 1 if y in num and df[y].nunique() > 10 else 0
    task = st.radio('予測の種類', ['分類（合否・退会など）', '回帰（売上・金額など）'], index=auto, horizontal=True, key=f'task:{y}') if y in num else '分類'
    clf = task.startswith('分類')
    pos = '（値をそのまま当てる）'
    if clf and df[y].nunique() > 2:
        pos = st.selectbox('当てたい値', ['（値をそのまま当てる）'] + values_of(df[y]), index=next((i + 1 for i, v in enumerate(values_of(df[y])) if v == '入社'), 0), key=f'pos:{y}_ml')
    cand = [c for c in df if c != y and (c in num or c in cat or c in date) and not is_id_like(df[c])]
    # 値が決まると答えも決まってしまう列（答えから作ったフラグなど）は、最初から外しておく
    known = df[df[y].notna()]
    leak = [c for c in cand if c in cat and known[c].nunique() > 1 and y in cat and known[y].nunique() > 1 and len(known) > 30
            and ((known.groupby(c, observed=True)[y].nunique() <= 1).all() or (known.groupby(y, observed=True)[c].nunique() <= 1).all())]
    use = st.multiselect('予測に使う列', cand, default=[c for c in cand if c not in leak and (c not in date or not df[c].isna().any())], key=f'use:{y}')
    if leak:
        st.caption(f'答えから作った列のようなので、外してあります: {"、".join(leak)}')
    st.caption('結果が決まったあとに分かる列（内定日など）は外してください。入れると、実際には使えないのに精度だけ高く見えます。')
    need(use, '予測に使う列を選んでください')
    tcol = st.selectbox('テストの分け方', ['ランダムに2割'] + [f'{c} の新しい2割' for c in date])
    if st.button('学習する', type='primary'):
        d = df.dropna(subset=[y]).reset_index(drop=True)
        n_, d_ = [c for c in use if c in num], [c for c in use if c in date]
        c_ = [c for c in use if c not in n_ + d_]
        X = prep_x(d, n_, c_, d_)
        if clf:
            Y = d[y].astype('string').str.strip().astype(object)
            Y = Y.where(Y == pos, 'それ以外') if not pos.startswith('（') else Y
            vc = Y.value_counts()
            if len(vc) < 2:
                st.error('予測したい列の値が1種類しかないため、学習できません')
                return
            if vc.min() < 10:
                st.error(f'データが足りません。どの値も10件以上必要です（今の最少は {vc.min()}件）')
                return
        else:
            Y = d[y].astype(float)
        if len(d) < 50:
            st.error('50行以上のデータが必要です')
            return
        if tcol.startswith('ランダム'):
            tr, te = train_test_split(np.arange(len(d)), test_size=.2, random_state=SEED, stratify=Y if clf else None)
        else:
            o = to_date(d[tcol.removesuffix(' の新しい2割')]).sort_values(na_position='first').index.to_numpy()
            tr, te = o[:int(len(o) * .8)], o[int(len(o) * .8):]
            if clf and (Y.iloc[tr].nunique() < Y.nunique() or Y.iloc[te].nunique() < 2 or Y.iloc[tr].value_counts().min() < 5):
                st.error('新しい2割で分けると値がかたよります。「ランダムに2割」を選んでください')
                return
        nx = [c for c in X if c not in c_]

        def mk(m, scale=False):
            t = [('n', make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True), StandardScaler()) if scale else SimpleImputer(strategy='median', keep_empty_features=True), nx),
                 ('c', OneHotEncoder(handle_unknown='infrequent_if_exist', max_categories=30, sparse_output=False), c_)]
            return make_pipeline(ColumnTransformer([a for a in t if a[2]]), m)
        if clf:
            ms = {'基準（一番多い値を答えるだけ）': mk(DummyClassifier()), 'ロジスティック回帰': mk(LogisticRegression(max_iter=2000), True),
                  'ランダムフォレスト': mk(RandomForestClassifier(200, min_samples_leaf=5, random_state=SEED, n_jobs=-1)), '勾配ブースティング': mk(HistGradientBoostingClassifier(random_state=SEED, max_iter=100, learning_rate=.05))}
            cv, sc = StratifiedKFold(5, shuffle=True, random_state=SEED), 'roc_auc' if Y.nunique() == 2 else 'f1_macro'
            lab = 'AUC' if Y.nunique() == 2 else 'F1（平均）'
        else:
            ms = {'基準（平均を答えるだけ）': mk(DummyRegressor()), 'リッジ回帰': mk(Ridge(), True),
                  'ランダムフォレスト': mk(RandomForestRegressor(200, min_samples_leaf=5, random_state=SEED, n_jobs=-1)), '勾配ブースティング': mk(HistGradientBoostingRegressor(random_state=SEED, max_iter=100, learning_rate=.05))}
            cv, sc, lab = KFold(5, shuffle=True, random_state=SEED), 'neg_mean_absolute_error', '平均誤差(MAE)'
        rows = []
        bar = st.progress(0., '学習中…')
        for i, (k, m) in enumerate(ms.items()):
            s = cross_val_score(m, X.iloc[tr], Y.iloc[tr], cv=cv, scoring=sc)
            rows.append({'モデル': k, 'score': s.mean(), lab: abs(s.mean()), 'ばらつき': s.std()})
            bar.progress((i + 1) / (len(ms) + 1), f'{k} まで完了')
        R = pd.DataFrame(rows).sort_values('score', ascending=False)
        best = R[~R['モデル'].str.startswith('基準')].iloc[0]['モデル']   # モデル選びは訓練データの交差検証だけで行い、テストは最後に1回だけ使う
        m = ms[best].fit(X.iloc[tr], Y.iloc[tr])
        P = m.predict(X.iloc[te])
        yt = Y.iloc[te]
        res = {'rank': R.drop(columns='score').round(3), 'best': best, 'clf': clf}
        if clf:
            res['metrics'] = {'正解率': f'{accuracy_score(yt, P):.1%}', '基準の正解率': f'{(yt == Y.iloc[tr].mode()[0]).mean():.1%}', 'F1（平均）': f'{f1_score(yt, P, average="macro"):.3f}'}
            if Y.nunique() == 2:
                res['metrics']['AUC'] = f'{roc_auc_score(yt == m.classes_[1], m.predict_proba(X.iloc[te])[:, 1]):.3f}'
            res['cm'] = pd.DataFrame(confusion_matrix(yt, P, labels=m.classes_), index=[f'実際: {c}' for c in m.classes_], columns=[f'予測: {c}' for c in m.classes_])
        else:
            res['metrics'] = {'平均誤差(MAE)': f'{mean_absolute_error(yt, P):,.2f}', 'RMSE': f'{root_mean_squared_error(yt, P):,.2f}', 'R²': f'{r2_score(yt, P):.3f}',
                              '基準のMAE': f'{(yt - Y.iloc[tr].mean()).abs().mean():,.2f}'}
            res['scatter'] = pd.DataFrame({'実際': yt.values, '予測': P})
        idx = te[:1000]
        pi = permutation_importance(m, X.iloc[idx], Y.iloc[idx], n_repeats=5, random_state=SEED, scoring=sc)
        res['imp'] = pd.DataFrame({'列': X.columns, '重要度': pi.importances_mean}).sort_values('重要度', ascending=False).head(15)
        res['final'] = ms[best].fit(X, Y)   # 新しいデータの予測用に、全データで学習し直す
        res['cols'], res['y'] = (n_, c_, d_), y
        bar.empty()
        S.ml = res
        S.ml_key = (id(S.df), y, task, pos, tuple(use), tcol)
    if S.get('ml_key') != (id(S.df), y, task, pos, tuple(use), tcol):
        return
    r = S.ml
    st.subheader(f'一番良かったモデル: {r["best"]}')
    metrics(r['metrics'].items())
    st.caption('学習に使っていない2割のデータでの成績です。基準とあまり変わらなければ、実際には使えません。')
    if float(r['metrics'].get('AUC', 0)) > .98 or float(r['metrics'].get('R²', 0)) > .98:
        st.warning('成績が良すぎます。答えが決まったあとに分かる列が「予測に使う列」に入っていないか確認してください。')
    show(r['rank'], hide_index=True)
    if r['clf']:
        show(r['cm'])
    else:
        s = r['scatter']
        lim = [float(s.min().min()), float(s.max().max())]
        chart(alt.Chart(s.head(3000)).mark_circle(color=BLUE, opacity=.5).encode(x=alt.X('実際:Q', scale=alt.Scale(domain=lim)), y=alt.Y('予測:Q', scale=alt.Scale(domain=lim)))
              + alt.Chart(pd.DataFrame({'x': lim})).mark_line(color=ORANGE).encode(x='x:Q', y='x:Q'))
    st.subheader('予測に効いている列')
    chart(alt.Chart(r['imp']).mark_bar(color=BLUE).encode(x=alt.X('重要度:Q', title='その列をでたらめにすると下がる成績'), y=alt.Y('列:N', sort='-x', title=None)), max(140, 30 * len(r['imp'])))
    st.caption('予測に役立つ列であって、結果の原因とは限りません。')
    up = st.file_uploader('新しいデータを予測する（学習に使ったのと同じ列が必要）', type=['csv', 'xlsx'], key='ml_up')
    if up:
        try:
            nw = read_table(up.getvalue(), up.name)
            nw.columns = [str(c).strip() for c in nw.columns]
        except Exception as e:
            st.error(f'読み込めませんでした: {e}')
            return
        lack = [c for c in sum(r['cols'], []) if c not in nw]
        if lack:
            st.error(f'足りない列があります: {"、".join(lack)}')
            return
        Xn = prep_x(nw, *r['cols'])
        out = nw.assign(**{f'{r["y"]}_予測': r['final'].predict(Xn)})
        if r['clf']:
            for i, k in enumerate(r['final'].classes_[:10]):
                out[f'確率_{k}'] = r['final'].predict_proba(Xn)[:, i].round(4)
        show(out.head(100))
        download(out, 'prediction.csv', '予測結果をCSVで保存')


# ---------- 10. クラスタリング ----------
def page_cluster(df):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler
    num, date, cat = cols_of(df)
    use = st.multiselect('グループ分けに使う列', num + [c for c in cat if c not in num], default=[c for c in num if not is_id_like(df[c])][:8])
    need(len(use) > 1, '列を2つ以上選んでください')
    d = df[use].dropna()
    if len(d) < len(df):
        st.caption(f'欠損のある {len(df) - len(d):,}行は除いています。')
    need(len(d) >= 30, '欠損のない行が30行以上必要です')
    X = StandardScaler().fit_transform(pd.get_dummies(d, columns=[c for c in use if c not in num], dtype=float))
    need(len(np.unique(X, axis=0)) > 8, '値の組み合わせが少なすぎて、グループ分けできません')

    @st.cache_data(show_spinner='グループ数を比べています…')
    def scores(X):
        n = min(3000, len(X))
        return [silhouette_score(X, KMeans(k, n_init=10, random_state=SEED).fit_predict(X), sample_size=n, random_state=SEED) for k in range(2, 9)]
    sc = pd.DataFrame({'グループ数': range(2, 9), 'まとまりの良さ': scores(X)})
    best = int(sc.loc[sc['まとまりの良さ'].idxmax(), 'グループ数'])
    chart(alt.Chart(sc).mark_line(point=True, color=BLUE).encode(x='グループ数:O', y=alt.Y('まとまりの良さ:Q', title='シルエットスコア', scale=alt.Scale(zero=False))), 220)
    if sc['まとまりの良さ'].max() < .25:
        st.warning('はっきりしたグループは見つかりにくいデータです。結果は目安として見てください。')
    k = st.slider('グループ数（初期値はスコアが一番高い数）', 2, 8, best, key='k_' + '_'.join(use))
    lab = KMeans(k, n_init=10, random_state=SEED).fit_predict(X) + 1
    t = d.assign(グループ=lab)
    n_, c_ = [c for c in use if c in num], [c for c in use if c not in num]
    g = t.groupby('グループ')
    out = g.size().to_frame('人数')
    if n_:
        out = out.join(g[n_].mean().round(2).add_suffix('（平均）'))
    for c in c_:
        out[f'{c}（最多）'] = g[c].agg(lambda s: s.mode().iloc[0])
    show(out.reset_index(), hide_index=True)
    if out['人数'].min() < len(d) * .02:
        st.warning('とても小さいグループがあります。外れ値だけが分かれた可能性が高いので、「前処理」の「外れ値を処理」をしてからやり直してください。')
    if n_:
        z = ((g[n_].mean() - d[n_].mean()) / d[n_].std()).reset_index().melt('グループ', var_name='列', value_name='差')
        b = alt.Chart(z).encode(x=alt.X('グループ:O'), y=alt.Y('列:N', title=None))
        st.write('**全体の平均との差**（オレンジ＝高い、青＝低い）')
        chart(b.mark_rect().encode(color=alt.Color('差:Q', scale=alt.Scale(domain=[-2, 0, 2], range=[BLUE, '#F3F4F6', ORANGE], interpolate='rgb', clamp=True), legend=None)) + b.mark_text().encode(text=alt.Text('差:Q', format='+.1f'), color=alt.value('#111827')), max(180, 44 * len(n_) + 60))
    download(df.join(t['グループ'].astype('Int64')), 'clustered.csv', 'グループ番号つきCSVを保存')


# ---------- 使い方（「❓ 使い方」を押したときだけ出る） ----------
START = '''**この順番で使います**

1. 「データを選ぶ」でCSVかExcelを選ぶ（はじめてなら「サンプルデータで試す」）
2. 「データ確認」で問題点を見る
3. 「前処理」で直す
4. 集計・グラフ・テストなど、知りたい処理を選ぶ

前処理で直した表や作った列は、ほかの処理にもそのまま使われます。

**どの処理を使う？**

| 知りたいこと | 処理 |
|---|---|
| どこがおかしいデータ？ | データ確認 |
| 店舗別・月別の数字 | 集計 |
| 分布や関係を目で見る | グラフ・相関 |
| AとBに本当に差がある？ | A/Bテスト |
| なぜ率が下がった？ | 課題発見 |
| 施策は効いた？ | 施策の効果 |
| 次はどうなる？ | 機械学習 |
| 似たもの同士に分けたい | クラスタリング |

**データの形**: 1行目が列名、2行目から1行1件の表にしてください。上にタイトル行があるExcelや、結合されたセルがある表は、先に直しておきます。
'''
TROUBLE = '''**選びたい列が出てこない**
- 数値の列が出ない: 「1,200円」のように文字が混ざっています。前処理の「数値に変換」で直します
- カテゴリの列が出ない: 値の種類が多すぎます。「キーワードで分類」や「数値を区分に分ける」でまとめてください
- 日付の列が出ない: 年月日がそろっていません。「2026/12/24」のような形にします

**まちがえて変更した**: 前処理の「1つ前に戻す」を押します（10回分まで）。最初からやり直すには、ファイルを選び直します

**読み込めない**: CSVの文字コードは UTF-8 か Shift-JIS にしてください

**作業が消えた**: ページを閉じたり、しばらく放っておくと、中身は消えます。前処理の「今の表をCSVで保存」で残してください

**会社のデータ**: インターネットに公開した版では、選んだファイルが外部のサーバーに送られます。社内データや個人情報は入れないでください
'''
HELP = {
'データ確認': '''
**できること**: 表を書き換えずに、問題点と列の中身を調べます。

**手順**
1. 「見つかった問題点」の表を見る
2. 右端の「前処理で選ぶ操作」に書いてある名前を、前処理で選んで直す
3. 直したら、もう一度ここで減ったかを確かめる

**見方**
- **欠損**: 空欄のこと。多い列は、なぜ空欄なのかを先に考えます
- **とても離れた値**: 入力まちがいの候補です。正しい値のこともあります
- **平均と中央値が大きくちがう**: 一部の大きな値に引っぱられています。代表の値には中央値を使います
''',
'前処理': '''
**できること**: 表の汚れを直したり、分析用の列を作ったりします。

**手順**
1. 「操作」を選ぶ
2. 対象の列などを決める
3. 「適用する」を押す（押すまでは変わりません）
4. 失敗したら「1つ前に戻す」

**おすすめの順番**: 文字を整える → 数値に変換・日付に変換 → 重複を削除 → 外れ値を処理 → 欠損を処理

**操作の選び方**

| やりたいこと | 操作 |
|---|---|
| 空白・全角・「なし」をそろえる | 文字を整える |
| 「1,200円」を計算できるように | 数値に変換 |
| 男・M・男性を1つに | 表記ゆれを統一 |
| 商品名などを大きく分類 | キーワードで分類 |
| 月別・曜日別に見たい | 日付から年・月・曜日を作る |
| 年代などに分けたい | 数値を区分に分ける |
| 「入社」だけを1に | 0/1フラグを作る |
| 単価・率を出す | 列どうしの計算 |

**注意**: 「まだ面接していない」のように理由のある空欄は、埋めないでください。機械学習に使う列の欠損は、埋めなくても自動で処理されます。
''',
'表の結合': '''
**できること**: 2つの表を1つにまとめます。

**手順**
1. 2つ目の表を選ぶ
2. つなぎ方を選ぶ
   - **横につなぐ**: 商品IDなど、同じIDの行に情報を足す
   - **縦に積み重ねる**: 1月分と2月分など、同じ形の表を足す
3. 「結果」の行数を確かめて、「この表を使う」を押す

**見方**
- 「キーが見つかった行」が低いときは、キーの列がちがうか、書き方がそろっていません
- 横につないで行数が増えたら、2つ目の表に同じIDが何行もあります。「重複は最初の1行だけ使う」をONにします
''',
'集計': '''
**できること**: グループ別の合計や平均、割合、月別の推移を出します。

**選び方**
- **グループ別**: 店舗別の件数・合計・平均。グループの列は2つ以上選べます
- **クロス集計**: 「店舗 × 商品」のように2つの軸で見る
- **割合（発生率）**: 入社率・購入率など。「数える値」に、数えたい結果を選びます
- **期間ごとの推移**: 日・週・月ごとの動き

**見方**: 割合を比べるときは、必ず件数もいっしょに見ます。10件中3件の30%は、偶然で大きく動きます。

**注意**: 今月など、途中までの期間は小さく出ます。
''',
'グラフ・相関': '''
**できること**: 数値の分布や、列どうしの関係を目で見ます。

**選び方**
- **ヒストグラム**: どのあたりの値が多いか
- **箱ひげ図**: グループごとのばらつきの比較
- **棒グラフ**: グループごとの平均・合計の比較
- **散布図**: 2つの数値の関係
- **相関**: たくさんの列の関係を一度に

**相関の見方**（目安）
- 0.7以上: 強い関係　／　0.4〜0.7: ほどほど　／　0.2以下: ほぼなし
- マイナスは「片方が増えると、もう片方が減る」

**注意**: 相関があっても原因とは限りません。相関が低くても、曲線の関係がかくれていることがあるので、散布図も見てください。
''',
'A/Bテスト': '''
**できること**: 2つのグループの差が、偶然で起きる程度のものかを調べます。

**手順**
1. 始める前に「必要な人数を計算する」で、集める人数を決める
2. データが集まったら「結果を判定する」を開く
3. グループの列と、A（基準）・B（比べる方）を選ぶ
4. 率を比べるか平均を比べるかを選び、結果の列を選ぶ

**見方**
- **p値**: 本当は差がないのに、偶然でこれ以上の差が出る確率。0.05より小さければ「差がある」と考えます
- **信頼区間**: 本当の差がありそうな範囲。0をまたぐと、差があるとは言い切れません
- **差の大きさ**: 差があっても、小さすぎて意味がないこともあります。必ず見てください

**注意**
- 途中で何度も見て、差が出たところでやめると、まちがった結論になりやすくなります
- 「差があるとは言い切れない」は「差がない」という意味ではありません
''',
'課題発見': '''
**できること**: 率が変わった原因や、弱い段階を探します。

**率の変化の原因（KPI分解）**
1. 日付・結果・成果とみなす値・原因を調べる軸を選ぶ
2. 「後半の始まりの日」を、変化が起きたころに合わせる
3. 影響の合計が大きい区分から見る
- **率が変わった影響**: その区分の中で、率が上がった・下がった
- **構成が変わった影響**: 率の高い区分・低い区分の割合が変わった

**月別の成果（コホート）**: 応募した月などでまとめ、月ごとの成果の率を見ます。新しい月は、まだ結果が出ていない人がいると低く出ます。

**段階ごとの通過率（ファネル）**: 書類通過日・面接日のような列を、進む順に選びます。列に値があれば「進んだ」と数えるので、空欄を埋めないでください。通過率が一番低い段階が、改善の候補です。
''',
'施策の効果': '''
**できること**: 全員に同じ条件で試せなかった施策の効果を、「差の差」という方法で測ります。

**考え方**: 施策をした店が +5、していない店も +2 なら、施策の効果は 5 − 2 = 3 と考えます。

**手順**
1. グループの列を選び、「施策を受けたグループ」を選ぶ
2. 日付の列と「施策を始めた日」を決める
3. 「効果を見る列」を選ぶ

**見方**
- **施策の効果（差の差）**: プラスなら、施策で増えた分
- **折れ線グラフ**: 点線より前で、2本の線が同じような動きをしているかを見ます。ちがう動きなら、この結果は使えません

**注意**: 同じ時期に別の施策もしていると、分けて測れません。店舗が数店しかないときの判定は、実際より「効果あり」に出やすくなります。
''',
'機械学習': '''
**できること**: 過去のデータから、結果を予測するモデルを作ります。

**手順**
1. 「予測したい列」を選ぶ
2. 種類を選ぶ（合否など＝分類、金額など＝回帰）
3. 「予測に使う列」から、結果のあとで分かる列を外す（一番大事です）
4. 「学習する」を押す
5. 新しいデータの予測は、画面の下でファイルを選ぶ

**見方**
- **基準との差**: 基準とほとんど変わらなければ、役に立つモデルではありません
- **AUC**: 0.5はでたらめと同じ、1に近いほど良い
- **平均誤差(MAE)**: 予測が平均でどれくらい外れるか
- **予測に効いている列**: 外すと成績が下がる列。原因という意味ではありません

**テストの分け方**: 将来を予測するなら「新しい2割」を選びます。実際の使い方に近い成績になります。

**注意**: 成績が良すぎるときは、答えに近い列が入っていないか疑ってください。
''',
'クラスタリング': '''
**できること**: 似ている行を集めて、グループに分けます。正解のない分け方です。

**手順**
1. グループ分けに使う列を選ぶ（3〜6列くらいが読みやすい）
2. グラフで、山が高いグループ数を見る
3. グループ数を変えて、意味が説明しやすい分け方を探す

**見方**
- **シルエットスコア**: 1に近いほど、はっきり分かれています。0.25より低いと、はっきりした分かれ方ではありません
- **全体の平均との差**: オレンジが平均より高い、青が低い。ここからグループの名前を考えます

**注意**: 極端な値があると、それだけのグループができます。先に前処理の「外れ値を処理」をしてください。
'''}


@st.dialog('使い方', width='large')
def show_help(now):
    names = ['はじめに'] + list(HELP) + ['困ったとき']
    k = st.selectbox('見たい項目', names, index=names.index(now) if now in names else 0)
    st.markdown(START if k == 'はじめに' else TROUBLE if k == '困ったとき' else HELP[k])


def title_bar():
    """タイトルと使い方のボタン。データを選ぶ前は「はじめに」、選んだ後は今の処理の説明を最初に出す"""
    with st.container(horizontal=True, vertical_alignment='center', horizontal_alignment='distribute'):
        st.subheader(APP_TITLE or ' ', width='stretch')
        if st.button('❓ 使い方', key='help_btn'):
            show_help((S.get('page') or S.get('last_page') or 'x はじめに').split(' ', 1)[1] if 'df' in S else 'はじめに')


# ---------- 画面 ----------
PAGES = {'🔍 データ確認': page_check, '🧹 前処理': page_prep, '🔗 表の結合': page_join, '📊 集計': page_agg, '📈 グラフ・相関': page_plot, '🧪 A/Bテスト': page_ab,
         '🔎 課題発見': page_issue, '⚖️ 施策の効果': page_did, '🤖 機械学習': page_ml, '🧩 クラスタリング': page_cluster}

title_bar()
with st.expander('データを選ぶ', expanded='df' not in S):
    f = st.file_uploader('CSV・Excel', type=['csv', 'xlsx'], key='main_up')
    if f and S.get('file_id') != f.file_id:
        try:
            t = read_table(f.getvalue(), f.name)
            if t.empty:
                raise ValueError('データの行がありません')
            load(t, f.name)
            S.file_id = f.file_id
            st.rerun()
        except Exception as e:
            st.error(f'読み込めませんでした: {e}')
    if st.button('サンプルデータで試す'):
        load(sample_data(), 'サンプル（架空の採用データ）')
        st.rerun()
if 'df' not in S:
    st.info('CSVかExcelを選ぶか、サンプルデータで試してください。')
    st.stop()
st.caption(f'{S.name}　{len(S.df):,}行 × {S.df.shape[1]}列')
page = st.pills('処理', list(PAGES), default=list(PAGES)[0], key='page') or S.get('last_page', list(PAGES)[0])   # もう一度押して選択が外れても同じ画面のまま
S.last_page = page
st.divider()
PAGES[page](S.df)
