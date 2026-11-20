import re, io, sys

SRC = r'paper\_v2_raw.tex'
DST = r'paper\_v2_body.tex'

CTRL = {
    r'\toprule\noalign{}', r'\midrule\noalign{}', r'\bottomrule\noalign{}',
    r'\endhead', r'\endlastfoot', r'\toprule', r'\midrule', r'\bottomrule',
}

src = io.open(SRC, encoding='utf-8').read().splitlines()

out = []
pending_cap = None
i = 0
n_tables = 0
while i < len(src):
    line = src[i]
    m = re.match(r'^\\textbf\{表(\d+) (.+)\}$', line.strip())
    if m:
        pending_cap = (m.group(1), m.group(2))
        i += 1
        # swallow the following blank line
        if i < len(src) and src[i].strip() == '':
            i += 1
        continue

    m = re.match(r'^\\begin\{longtable\}\[\]\{@\{\}([^{}]*(?:\{[^{}]*\}[^{}]*)*)@\{\}\}$', line.strip())
    if m:
        spec = m.group(1)
        n_tables += 1
        num, title = pending_cap if pending_cap else (str(n_tables), '未命名表')
        pending_cap = None
        # gather block
        j = i + 1
        block = []
        while j < len(src) and not src[j].startswith(r'\end{longtable}'):
            block.append(src[j])
            j += 1
        rows = [b.rstrip() for b in block if b.strip() not in CTRL and b.strip() != '']
        out.append(r'\begin{table}[htbp]')
        out.append(r'  \centering')
        out.append(r'  \caption{%s}\label{tab:%s}' % (title, num))
        out.append(r'  \begin{tabular}{%s}' % spec)
        out.append(r'    \toprule')
        for k, r in enumerate(rows):
            out.append('    ' + r)
            if k == 0:
                out.append(r'    \midrule')
        out.append(r'    \bottomrule')
        out.append(r'  \end{tabular}')
        out.append(r'\end{table}')
        i = j + 1
        continue

    out.append(line)
    i += 1

text = '\n'.join(out)

# 1. drop pandoc auto labels on headings, strip numeric prefixes
def fix_heading(mo):
    cmd, title = mo.group(1), mo.group(2)
    title = re.sub(r'^[\d]+(\.[\d]+)*\s+', '', title)
    return '\\%s{%s}' % (cmd, title)

text = re.sub(r'\\(section|subsection|subsubsection)\{([^{}]*)\}(?:\\label\{[^{}]*\})?', fix_heading, text)

# 2. show every remaining gap in red
text = text.replace('待补充', r'\tbd{}')

# 3. tidy
text = text.replace(r'\noalign{}', '')
text = re.sub(r'\n{3,}', '\n\n', text)

io.open(DST, 'w', encoding='utf-8', newline='\n').write(text + '\n')
print('tables:', n_tables, 'lines:', len(out), '->', DST)
