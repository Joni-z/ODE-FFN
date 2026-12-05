"""Convert presentations/final-talk/deck-spec.json into Google Slides batchUpdate requests, one file per slide."""
import json, sys, os
SPEC = '/Users/mr.z/Projects/ODEFFN/presentations/final-talk/deck-spec.json'
RAW = 'https://raw.githubusercontent.com/Joni-z/ODE-FFN/main/presentations/final-talk/'
OUT = os.environ.get('GSLIDES_OUT', '.')
EMU = 914400
d = json.load(open(SPEC)); FONT = d['font']
def emu(v): return int(round(v * EMU))
def rgb(h):
    h = h.lstrip('#'); return {'red': round(int(h[0:2], 16) / 255, 3), 'green': round(int(h[2:4], 16) / 255, 3), 'blue': round(int(h[4:6], 16) / 255, 3)}
def props(page, e):
    return {'pageObjectId': page, 'size': {'width': {'magnitude': emu(e['w']), 'unit': 'EMU'}, 'height': {'magnitude': emu(e['h']), 'unit': 'EMU'}},
            'transform': {'scaleX': 1, 'scaleY': 1, 'translateX': emu(e['x']), 'translateY': emu(e['y']), 'unit': 'EMU'}}
def u16(s): return len(s.encode('utf-16-le')) // 2
ALIGN = {'left': 'START', 'center': 'CENTER', 'right': 'END', None: 'START'}
def style(size=None, bold=None, color=None, font=True):
    st, f = {}, []
    if font: st['fontFamily'] = FONT; f.append('fontFamily')
    if size: st['fontSize'] = {'magnitude': size, 'unit': 'PT'}; f.append('fontSize')
    if bold is not None: st['bold'] = bool(bold); f.append('bold')
    if color: st['foregroundColor'] = {'opaqueColor': {'rgbColor': rgb(color)}}; f.append('foregroundColor')
    return st, ','.join(f)
summary = []
from PIL import ImageFont
def fit(t):
    for size in (26, 25, 24, 23, 22):
        f = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf', size * 10)
        if f.getlength(t) / 10 <= 9.0 * 72 * 0.98: return size
    return 22
for s_ in d['slides']:
    if s_['id'] == 'title': continue
    e0 = s_['elements'][0]; e0['size'] = fit(e0['text'].replace('\n', ' ')); e0['h'] = 0.473
    for e in s_['elements']:
        if e['type'] == 'rect' and abs(e['y'] - 1.237) < 1e-3: e['y'] = 0.803
for si, s in enumerate(d['slides']):
    page = f"s{si:02d}_{s['id'].replace('-', '_')}"[:50]
    R = [{'createSlide': {'objectId': page, 'insertionIndex': si, 'slideLayoutReference': {'predefinedLayout': 'BLANK'}}}]
    for ei, e in enumerate(s['elements']):
        oid = f"{page}_e{ei}"[:50]
        t = e['type']
        if t == 'rect':
            R.append({'createShape': {'objectId': oid, 'shapeType': 'RECTANGLE', 'elementProperties': props(page, e)}})
            R.append({'updateShapeProperties': {'objectId': oid, 'shapeProperties': {'shapeBackgroundFill': {'solidFill': {'color': {'rgbColor': rgb(e['fill'])}}}, 'outline': {'propertyState': 'NOT_RENDERED'}}, 'fields': 'shapeBackgroundFill.solidFill.color,outline.propertyState'}})
        elif t == 'image':
            R.append({'createImage': {'objectId': oid, 'url': RAW + e['path'], 'elementProperties': props(page, e)}})
        elif t == 'text':
            lines = [''.join(r['text'] for r in line) for line in e['runs']] if e.get('runs') else e['text'].split('\n')
            text = '\n'.join(lines)
            R.append({'createShape': {'objectId': oid, 'shapeType': 'TEXT_BOX', 'elementProperties': props(page, e)}})
            R.append({'insertText': {'objectId': oid, 'text': text}})
            st, f = style(e.get('size'), e.get('bold', False), e.get('color', d['colors']['ink']))
            R.append({'updateTextStyle': {'objectId': oid, 'textRange': {'type': 'ALL'}, 'style': st, 'fields': f}})
            if e.get('runs'):
                pos = 0
                for line in e['runs']:
                    for r in line:
                        n = u16(r['text'])
                        if n and any(k in r for k in ('bold', 'color', 'size')):
                            st2, f2 = style(r.get('size'), r.get('bold'), r.get('color'), font=False)
                            R.append({'updateTextStyle': {'objectId': oid, 'textRange': {'type': 'FIXED_RANGE', 'startIndex': pos, 'endIndex': pos + n}, 'style': st2, 'fields': f2}})
                        pos += n
                    pos += 1
            ps, pf = {}, []
            if ALIGN.get(e.get('align'), 'START') != 'START': ps['alignment'] = ALIGN[e.get('align')]; pf.append('alignment')
            if e.get('space_after'): ps['spaceBelow'] = {'magnitude': e['space_after'], 'unit': 'PT'}; pf.append('spaceBelow')
            if pf: R.append({'updateParagraphStyle': {'objectId': oid, 'textRange': {'type': 'ALL'}, 'style': ps, 'fields': ','.join(pf)}})
            if e.get('bullets'):
                R.append({'createParagraphBullets': {'objectId': oid, 'textRange': {'type': 'ALL'}, 'bulletPreset': 'BULLET_DISC_CIRCLE_SQUARE'}})
        elif t == 'table':
            rows, ncol = e['rows'], len(e['rows'][0])
            R.append({'createTable': {'objectId': oid, 'rows': len(rows), 'columns': ncol, 'elementProperties': props(page, e)}})
            for c, wdt in enumerate(e['col_widths']):
                R.append({'updateTableColumnProperties': {'objectId': oid, 'columnIndices': [c], 'tableColumnProperties': {'columnWidth': {'magnitude': emu(wdt), 'unit': 'EMU'}}, 'fields': 'columnWidth'}})
            for r_i, row in enumerate(rows):
                R.append({'updateTableRowProperties': {'objectId': oid, 'rowIndices': [r_i], 'tableRowProperties': {'minRowHeight': {'magnitude': emu(e['row_heights'][r_i]), 'unit': 'EMU'}}, 'fields': 'minRowHeight'}})
                for c, cell in enumerate(row):
                    if not cell: continue
                    loc = {'rowIndex': r_i, 'columnIndex': c}
                    R.append({'insertText': {'objectId': oid, 'cellLocation': loc, 'text': cell}})
                    sty = e.get('styles', {}).get(f'{r_i},{c}', {})
                    bold = sty.get('bold', e.get('header') and r_i == 0)
                    st, f = style(e['size'], bold, sty.get('color', d['colors']['ink']))
                    R.append({'updateTextStyle': {'objectId': oid, 'cellLocation': loc, 'textRange': {'type': 'ALL'}, 'style': st, 'fields': f}})
                    if ALIGN.get(e['col_align'][c], 'START') != 'START': R.append({'updateParagraphStyle': {'objectId': oid, 'cellLocation': loc, 'textRange': {'type': 'ALL'}, 'style': {'alignment': ALIGN[e['col_align'][c]]}, 'fields': 'alignment'}})
            whole = {'location': {'rowIndex': 0, 'columnIndex': 0}, 'rowSpan': len(rows), 'columnSpan': ncol}
            R.append({'updateTableCellProperties': {'objectId': oid, 'tableRange': whole, 'tableCellProperties': {'contentAlignment': 'MIDDLE'}, 'fields': 'contentAlignment'}})
            R.append({'updateTableBorderProperties': {'objectId': oid, 'tableRange': whole, 'borderPosition': 'ALL', 'tableBorderProperties': {'tableBorderFill': {'solidFill': {'color': {'rgbColor': rgb('D9DDE1')}}}, 'weight': {'magnitude': 0.75, 'unit': 'PT'}}, 'fields': 'tableBorderFill,weight'}})
            for pos in ('INNER_VERTICAL', 'LEFT', 'RIGHT'):
                R.append({'updateTableBorderProperties': {'objectId': oid, 'tableRange': whole, 'borderPosition': pos, 'tableBorderProperties': {'tableBorderFill': {'solidFill': {'color': {'rgbColor': rgb('FFFFFF')}, 'alpha': 0}}}, 'fields': 'tableBorderFill'}})
    json.dump(R, open(os.path.join(OUT, f'slide{si:02d}.json'), 'w'), separators=(',', ':'), ensure_ascii=False)
    summary.append((page, len(R), len(json.dumps(R, ensure_ascii=False))))
json.dump({s['id']: s.get('notes', '') for s in d['slides']}, open(os.path.join(OUT, 'notes.json'), 'w'), ensure_ascii=False, indent=0)
for x in summary: print(*x)
