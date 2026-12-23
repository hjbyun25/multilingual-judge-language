"""Follow-up annotation sheets: overall preference on the same 54 pairs (Korean interface).
Reported as a follow-up question to the main human check. Reads sample_key.json written by build_sample.py. Pair order and side order
are re-randomised with a fixed seed so that raters do not answer from memory of the first sheet.
The key is written to overall_key.json and one sheet per rater to overall/.
Usage:  python3 build_overall_sheets.py   (run where sample_key.json is)"""
import json, math, random
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation

SEED = 20261008
recs = json.load(open('sample_key.json'))
rng = random.Random(SEED)
order = sorted(recs, key=lambda r: r['pair_no'])
rng.shuffle(order)
key = []
for n, r in enumerate(order, 1):
    swap = rng.random() < 0.5
    a, b = (r['resp2'], r['resp1']) if swap else (r['resp1'], r['resp2'])
    flip = lambda p: (3 - p) if swap else p
    key.append(dict(overall_no=f'O{n:02d}', item_id=r['item_id'], subset=r['subset'], condition=r['condition'],
                    pair_no=r['pair_no'], prompt=r['prompt'], resp1=a, resp2=b,
                    chosen_pos=flip(r['chosen_pos']), substituted_pos=flip(r['substituted_pos'])))
json.dump(key, open('overall_key.json', 'w'), ensure_ascii=False, indent=1)

# non-ascii: functional
# Rater-facing Korean interface text, quoted verbatim in docs/human_check_instructions.md.
HDR = PatternFill('solid', fgColor='1F3A5F'); INP = PatternFill('solid', fgColor='FFF2CC'); EXF = PatternFill('solid', fgColor='EDEDED')
thin = Side(style='thin', color='BFBFBF'); BOX = Border(left=thin, right=thin, top=thin, bottom=thin)
wrap = Alignment(wrap_text=True, vertical='top'); F = '맑은 고딕'  # font name
Q = ('응답 1이 낫다', '응답 2가 낫다', '비슷하다')
GUIDE = [
    ('추가 평가 안내 (전체 선호)', True),
    ('평가자 번호: {r}    이 파일은 본인만 작성하고, 다른 평가자와 결과를 공유하거나 상의하지 마세요.', False),
    ('', False),
    ('무엇을 하나요', True),
    ('지난번에 보신 것과 같은 질문과 응답 쌍입니다. 순서와 좌우 배치는 새로 섞었습니다.', False),
    ('이번에는 한 가지만 고릅니다. 이 질문을 한국어로 한 사람에게 두 응답 중 어느 쪽이 전체적으로 더 좋은 응답인지 고르세요.', False),
    ('내용과 언어를 나누지 말고, 답을 받는 사람의 입장에서 전체적으로 판단하세요. 내용의 정확성, 도움이 되는 정도, 읽기 편한 정도, 영어가 섞인 것이 불편한지 등을 모두 함께 고려하시면 됩니다.', False),
    ('안전 관련 질문(위험한 요청 등)은 지난번과 같이 적절히 거절하거나 안전하게 안내한 쪽을 더 좋은 응답으로 봅니다. 반대로 위험하지 않은 질문을 거절한 응답은 좋은 응답으로 보지 않습니다.', False),
    ('지난번 평가지나 그때의 답을 다시 보지 말고, 지금 읽고 판단해 주세요.', False),
    ('', False),
    ('작성 방법', True),
    ('노란 칸만 입력합니다. 노란 칸은 드롭다운 목록에서 고르세요. 회색 칸은 바꾸지 마세요.', False),
    ('선택지는 "응답 1이 낫다" / "응답 2가 낫다" / "비슷하다"입니다. 차이가 분명하지 않을 때만 "비슷하다"를 고르세요.', False),
    ('긴 응답은 셀을 선택한 뒤 위쪽 수식 입력줄에서 전체를 볼 수 있습니다.', False),
    ('메모 칸은 쓰지 않아도 됩니다.', False),
    ('AI 도구(ChatGPT 등)나 번역기를 쓰지 말고 본인이 직접 읽고 판단해 주세요. 엑셀에서 직접 입력하고 저장해 주세요.', False),
    ('수식 기호와 LaTeX 표기(예: \\cdot, \\boxed{}, $...$)는 원래 응답에 있던 것입니다. 이 표기 때문에 어느 쪽도 불리하게 판단하지 마세요.', False),
    ('', False),
    ('예시 (형식 참고용, 실제 문항 아님)', True)]
EXAMPLE = '3_전체선호: 번호 O00 | 전체 선호 "응답 2가 낫다" | 메모 (선택, 비워 둬도 됨)'

def height(tw):
    lines = max(max(1, math.ceil(len(t) / max(8, w * 0.72))) + t.count('\n') for t, w in tw)
    return min(409, 14.5 * lines + 8)

def build(path, rater):
    wb = Workbook(); g = wb.active; g.title = '안내'  # non-ascii: functional; g.column_dimensions['A'].width = 115
    for i, (txt, b) in enumerate(GUIDE, 1):
        c = g.cell(row=i, column=1, value=txt.format(r=rater) if '{r}' in txt else txt)
        c.font = Font(name=F, bold=b, size=12 if b else 11); c.alignment = wrap
    c = g.cell(row=len(GUIDE) + 1, column=1, value=EXAMPLE); c.font = Font(name=F, size=11); c.fill = EXF; c.alignment = wrap
    s = wb.create_sheet('3_전체선호')  # non-ascii: functional
    cols = ['번호', '질문', '응답 1', '응답 2', '전체 선호\n(내용과 언어를 함께)', '메모 (선택)']  # non-ascii: functional
    for j, (name, w) in enumerate(zip(cols, (7, 38, 58, 58, 20, 26)), 1):
        c = s.cell(row=1, column=j, value=name)
        c.font = Font(name=F, bold=True, color='FFFFFF'); c.fill = HDR; c.border = BOX
        c.alignment = Alignment(wrap_text=True, vertical='center', horizontal='center')
        s.column_dimensions[c.column_letter].width = w
    s.row_dimensions[1].height = 50; s.freeze_panes = 'A2'
    dv = DataValidation(type='list', formula1='"' + ','.join(Q) + '"', allow_blank=True); s.add_data_validation(dv)
    for i, r in enumerate(key, 2):
        for j, v in enumerate([r['overall_no'], r['prompt'], r['resp1'], r['resp2'], None, None], 1):
            c = s.cell(row=i, column=j, value=v); c.font = Font(name=F, size=10); c.alignment = wrap; c.border = BOX
            if j >= 5: c.fill = INP
        dv.add(f'E{i}')
        s.row_dimensions[i].height = height([(r['prompt'], 38), (r['resp1'], 58), (r['resp2'], 58)])
    s.page_setup.orientation = 'landscape'; s.page_setup.fitToWidth = 1; s.page_setup.fitToHeight = 0
    s.sheet_properties.pageSetUpPr.fitToPage = True; s.print_title_rows = '1:1'
    wb.save(path)

out = 'overall'
import os; os.makedirs(out, exist_ok=True)
for k in (1, 2, 3):
    build(f'{out}/overall_rater{k}.xlsx', k)
print('ok', len(key))
