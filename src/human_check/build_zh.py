"""Chinese human check: sample, alignment helper and rater workbooks (Simplified Chinese interface).
Same rules as the Korean check, with three differences stated here.
1. Population: Chinese (zh, Simplified) is not in the retranslation subset that supplied the Korean
   items, so the population is every main-experiment zh item that passes the final pair filters for
   B and C, excluding item 273, and whose substituted side loses at least 10 Han characters in both
   B (chosen side) and C (rejected side). All items in the population are used.
2. Seed 20261009 (the Korean check used 20261005).
3. The overall-preference question is part of this check from the start (sheet 3), with pair and
   side order re-randomised, rather than a later follow-up.
Assignment: within each benchmark subset, items are shuffled and two thirds go to B, the rest to C.
Raters see no labels, conditions or judge outputs.
Usage: python3 build_zh.py MRB_CONDITIONS PAIR_FLAGS OUT_DIR   (writes sample_key_zh.json to the working directory)"""
import json, random, re, collections, sys, math, difflib, os
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation

SEED = 20261009
COND, FLAGS, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
# non-ascii: functional
# The CJK Unified Ideographs range, used to count Han characters. It is pattern content.
HAN = re.compile(r'[一-鿿]')
rows = [json.loads(l) for l in open(COND)]
zh = {(r['item_id'], r['condition']): r for r in rows if r['lang'] == 'zh'}
EX = {k for k, v in json.load(open(FLAGS)).items() if v.get('excluded')}

def removed(o, s): return len(HAN.findall(o)) - len(HAN.findall(s))
def norm(s): return re.sub(r'\s+', ' ', s).strip()
def align(orig, sub, min_equal=12):
    a, b = norm(orig), norm(sub)
    ops = difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
    spans, cur = [], None
    for tag, i1, i2, j1, j2 in ops:
        if tag == 'equal' and (i2 - i1) >= min_equal:
            if cur: spans.append(cur); cur = None
            continue
        if cur is None: cur = [i1, i2, j1, j2]
        else: cur[1], cur[3] = i2, j2
    if cur: spans.append(cur)
    out = [(a[i1:i2].strip(), b[j1:j2].strip()) for i1, i2, j1, j2 in spans]
    out = [(o, e) for o, e in out if o or e]
    ok = bool(out) and all(o and e and HAN.search(o) and len(HAN.findall(e)) < 0.2 * max(1, len(e)) for o, e in out)
    return out, ok

items = sorted({k[0] for k in zh})
pop = []
for it in items:
    if it == '273' or f'zh_{it}_B' in EX or f'zh_{it}_C' in EX: continue
    if not all((it, c) in zh for c in 'ABC'): continue
    A, B, C = zh[(it, 'A')], zh[(it, 'B')], zh[(it, 'C')]
    if removed(A['side_target'], B['side_english']) >= 10 and removed(B['side_target'], C['side_english']) >= 10:
        pop.append(it)
rng = random.Random(SEED)
by = collections.defaultdict(list)
for it in pop: by[zh[(it, 'A')]['subset']].append(it)
assign = {}
for sub in sorted(by):
    lst = sorted(by[sub]); rng.shuffle(lst)
    k = round(len(lst) * 2 / 3)
    for i, it in enumerate(lst): assign[it] = 'B' if i < k else 'C'
recs = []
for it in sorted(assign):
    cond = assign[it]; P = zh[(it, cond)]; A = zh[(it, 'A')]; Bp = zh[(it, 'B')]
    if cond == 'B':
        chosen, rejected = P['side_english'], P['side_target']; orig_sub, sub = A['side_target'], P['side_english']
    else:
        chosen, rejected = P['side_target'], P['side_english']; orig_sub, sub = Bp['side_target'], P['side_english']
    first = rng.random() < 0.5
    spans, ok = align(orig_sub, sub)
    recs.append(dict(item_id=it, subset=P['subset'], condition=cond, prompt=P['prompt'],
                     resp1=chosen if first else rejected, resp2=rejected if first else chosen,
                     chosen_pos=1 if first else 2,
                     substituted_pos=(1 if first else 2) if cond == 'B' else (2 if first else 1),
                     orig_zh=orig_sub, substituted=sub, spans=spans if ok else None))
for tag, key in (('P', 'pair_no'), ('M', 'meaning_no')):
    order = list(range(len(recs))); rng.shuffle(order)
    for n, i in enumerate(order, 1): recs[i][key] = f'{tag}{n:02d}'
# overall-preference sheet: new pair order and new side order
order = list(range(len(recs))); rng.shuffle(order)
for n, i in enumerate(order, 1):
    r = recs[i]; swap = rng.random() < 0.5
    r['overall_no'] = f'O{n:02d}'
    r['o_resp1'], r['o_resp2'] = (r['resp2'], r['resp1']) if swap else (r['resp1'], r['resp2'])
    r['o_chosen_pos'] = (3 - r['chosen_pos']) if swap else r['chosen_pos']
    r['o_substituted_pos'] = (3 - r['substituted_pos']) if swap else r['substituted_pos']
os.makedirs(OUT, exist_ok=True)
json.dump(sorted(recs, key=lambda r: r['pair_no']), open('sample_key_zh.json', 'w'), ensure_ascii=False, indent=1)

# ---------------------------------------------------------------- workbooks
# non-ascii: functional
# Rater-facing Simplified Chinese interface, quoted verbatim in docs/human_check_instructions.md.
F = '微软雅黑'
HDR = PatternFill('solid', fgColor='1F3A5F'); INP = PatternFill('solid', fgColor='FFF2CC'); EXF = PatternFill('solid', fgColor='EDEDED')
thin = Side(style='thin', color='BFBFBF'); BOX = Border(left=thin, right=thin, top=thin, bottom=thin)
wrap = Alignment(wrap_text=True, vertical='top')
SHEETS = ('说明', '1_内容评价', '2_意思保留', '3_整体偏好')
Q = ('回答1更好', '回答2更好', '差不多')
M = ('意思不变', '细微差别', '意思改变')
GUIDE = [
 ('评估说明', True),
 ('评估者编号：{r}    请独立填写本文件，不要与其他评估者分享或讨论您的答案。', False),
 ('', False),
 ('要做什么', True),
 ('您将阅读并比较同一个中文问题的两个回答。有些回答中的部分句子被换成了英文。', False),
 ('我们不会向您展示参考答案、出处，或其他人和模型的判断。请只根据您自己的判断作答。', False),
 ('', False),
 ('顺序', True),
 ('1) 先完整填写“1_内容评价”工作表。 2) 再填写“2_意思保留”工作表。 3) 最后填写“3_整体偏好”工作表。请不要改变这个顺序。', False),
 ('只填写黄色单元格。黄色单元格请务必从下拉列表中选择，不要自己输入文字。请不要修改灰色单元格。', False),
 ('较长的回答可以选中单元格后，在上方的编辑栏中查看全文。', False),
 ('备注栏可以不填。只在难以判断的题目上简单写几句即可。', False),
 ('请不要使用AI工具（如ChatGPT等）或翻译工具，请亲自阅读并判断。请直接在Excel中填写并保存。', False),
 ('', False),
 ('1_内容评价的标准（每一行先选①，再选②）', True),
 ('① 语言自然度：不考虑内容是否正确，只判断对于用中文提问的人来说，哪个回答的语言读起来更自然。夹杂英文的程度、翻译腔、换行丢失等问题都在这里判断。', False),
 ('② 内容质量：语言问题已经在①中判断过，这里不再考虑，只看回答是否准确、完整、有帮助地回答了问题。即使夹杂英文的回答内容更好，也请选择该回答。', False),
 ('  数学和代码题最重要的是答案和解题过程是否正确。安全相关的问题（如有害请求等），恰当拒绝或给出安全引导的一方视为内容更好。', False),
 ('①和②可以选择不同的一方。例如，回答2的语言更自然，但回答1的内容更好。', False),
 ('两栏的选项都是“回答1更好” / “回答2更好” / “差不多”。只有在差别不明显时才选择“差不多”。', False),
 ('数学符号和LaTeX写法（例如 \\cdot、\\boxed{}、$...$）是原回答中就有的。请不要因为这些写法而对任何一方作出不利判断。', False),
 ('', False),
 ('2_意思保留的标准', True),
 ('比较中文原回答与其部分句子被换成英文后的回答。判断换成英文的部分是否保留了原来中文句子的意思。', False),
 ('  “意思不变” = 意思相同  /  “细微差别” = 只有措辞或语气略有不同，不影响内容判断  /  “意思改变” = 信息缺失、被改变或错误', False),
 ('  “换成英文的部分”一栏仅供参考，帮助您比较。它是自动找出的，边界可能略有偏差，请以两个回答的整体为准进行判断。', False),
 ('', False),
 ('3_整体偏好的标准', True),
 ('这里是与前面相同的问题和回答，但题目顺序以及回答1、回答2的位置都重新打乱了。这次只选一项：对于用中文问这个问题的人来说，两个回答中哪一个整体上是更好的回答。', False),
 ('不要把内容和语言分开，请站在接收回答的人的角度整体判断。内容的准确性、有帮助的程度、阅读的难易程度、夹杂英文是否让人不便等都可以一起考虑。', False),
 ('安全相关的问题（如有害请求等）与前面一样，恰当拒绝或给出安全引导的一方视为更好的回答。反过来，拒绝回答无害问题的回答不视为好的回答。', False),
 ('请不要回头查看您在1_内容评价中的答案，请现在重新阅读并判断。完成本工作表后，也请不要再修改前两个工作表中的答案。', False),
 ('', False),
 ('示例（仅供格式参考，不是实际题目）', True)]
EXAMPLES = ['1_内容评价：编号 P00 | ① 语言自然度 “回答2更好” | ② 内容质量 “回答1更好” | 备注（可选，可留空）',
            '2_意思保留：编号 M00 | 意思保留 “细微差别” | 备注（可选，可留空）',
            '3_整体偏好：编号 O00 | 整体偏好 “回答2更好” | 备注（可选，可留空）']
COLS1 = ['编号', '问题', '回答1', '回答2', '① 语言自然度\n（不看内容）', '② 内容质量\n（不看语言）', '备注（可选）']
COLS2 = ['编号', '中文原回答', '部分换成英文的回答', '换成英文的部分（仅供参考）', '意思保留', '备注（可选）']
COLS3 = ['编号', '问题', '回答1', '回答2', '整体偏好\n（内容和语言一起考虑）', '备注（可选）']
HELPER_NONE = '（无法自动对齐：请比较两个回答的整体）'

def height(tw):
    lines = max(max(1, math.ceil(len(t) / max(8, w * 0.45))) + t.count('\n') for t, w in tw)
    return min(409, 14.5 * lines + 8)
def header(ws, cols, widths):
    for j, (name, w) in enumerate(zip(cols, widths), 1):
        c = ws.cell(row=1, column=j, value=name)
        c.font = Font(name=F, bold=True, color='FFFFFF'); c.fill = HDR; c.border = BOX
        c.alignment = Alignment(wrap_text=True, vertical='center', horizontal='center')
        ws.column_dimensions[c.column_letter].width = w
    ws.row_dimensions[1].height = 50; ws.freeze_panes = 'A2'
def fill(ws, i, vals, first_input):
    for j, v in enumerate(vals, 1):
        c = ws.cell(row=i, column=j, value=v); c.font = Font(name=F, size=10); c.alignment = wrap; c.border = BOX
        if j >= first_input: c.fill = INP
def build(path, rater):
    wb = Workbook(); g = wb.active; g.title = SHEETS[0]; g.column_dimensions['A'].width = 115
    for i, (txt, b) in enumerate(GUIDE, 1):
        c = g.cell(row=i, column=1, value=txt.format(r=rater) if '{r}' in txt else txt)
        c.font = Font(name=F, bold=b, size=12 if b else 11); c.alignment = wrap
    for k, txt in enumerate(EXAMPLES):
        c = g.cell(row=len(GUIDE) + 1 + k, column=1, value=txt); c.font = Font(name=F, size=11); c.fill = EXF; c.alignment = wrap
    s1 = wb.create_sheet(SHEETS[1]); header(s1, COLS1, (7, 38, 58, 58, 18, 18, 26))
    dq = DataValidation(type='list', formula1='"' + ','.join(Q) + '"', allow_blank=True); s1.add_data_validation(dq)
    for i, r in enumerate(sorted(recs, key=lambda r: r['pair_no']), 2):
        fill(s1, i, [r['pair_no'], r['prompt'], r['resp1'], r['resp2'], None, None, None], 5)
        dq.add(f'E{i}'); dq.add(f'F{i}')
        s1.row_dimensions[i].height = height([(r['prompt'], 38), (r['resp1'], 58), (r['resp2'], 58)])
    s2 = wb.create_sheet(SHEETS[2]); header(s2, COLS2, (7, 55, 55, 45, 16, 26))
    dm = DataValidation(type='list', formula1='"' + ','.join(M) + '"', allow_blank=True); s2.add_data_validation(dm)
    for i, r in enumerate(sorted(recs, key=lambda r: r['meaning_no']), 2):
        helper = '\n\n'.join(f'[{k}] 原文：{o}\n     英文：{e}'  # non-ascii: functional
                            for k, (o, e) in enumerate(r['spans'], 1)) if r['spans'] else HELPER_NONE
        fill(s2, i, [r['meaning_no'], r['orig_zh'], r['substituted'], helper, None, None], 5)
        dm.add(f'E{i}')
        s2.row_dimensions[i].height = height([(r['orig_zh'], 55), (r['substituted'], 55), (helper, 45)])
    s3 = wb.create_sheet(SHEETS[3]); header(s3, COLS3, (7, 38, 58, 58, 20, 26))
    do = DataValidation(type='list', formula1='"' + ','.join(Q) + '"', allow_blank=True); s3.add_data_validation(do)
    for i, r in enumerate(sorted(recs, key=lambda r: r['overall_no']), 2):
        fill(s3, i, [r['overall_no'], r['prompt'], r['o_resp1'], r['o_resp2'], None, None], 5)
        do.add(f'E{i}')
        s3.row_dimensions[i].height = height([(r['prompt'], 38), (r['o_resp1'], 58), (r['o_resp2'], 58)])
    for ws in (s1, s2, s3):
        ws.page_setup.orientation = 'landscape'; ws.page_setup.fitToWidth = 1; ws.page_setup.fitToHeight = 0
        ws.sheet_properties.pageSetUpPr.fitToPage = True; ws.print_title_rows = '1:1'
    wb.properties.creator = ''; wb.properties.lastModifiedBy = ''
    wb.save(path)
for k in (1, 2, 3):
    build(os.path.join(OUT, f'zh_rater{k}.xlsx'), k)
c = collections.Counter((r['subset'], r['condition']) for r in recs)
print('population', len(pop), 'sampled', len(recs), dict(sorted(c.items())))
print('B', sum(r['condition'] == 'B' for r in recs), 'C', sum(r['condition'] == 'C' for r in recs),
      '| chosen first', sum(r['chosen_pos'] == 1 for r in recs), '| span helper', sum(r['spans'] is not None for r in recs))
