# -*- coding: utf-8 -*-
"""main.tex 静态校验：结构配对 + 与 draft_v2.md 的逐段中文比对。"""
import io, re, collections

TEX = r'paper\main.tex'
MD = r'paper\draft_v2.md'
REPORT = r'paper\_verify.txt'

tex = io.open(TEX, encoding='utf-8').read()
md = io.open(MD, encoding='utf-8').read()

out = []
def say(s=''):
    out.append(s)

problems = []

# ---------- 1. 花括号 ----------
depth = 0
line = 1
i = 0
while i < len(tex):
    c = tex[i]
    if c == '\\':
        i += 2
        continue
    if c == '\n':
        line += 1
    elif c == '{':
        depth += 1
    elif c == '}':
        depth -= 1
        if depth < 0:
            problems.append('brace: 多余的 } 在第 %d 行' % line)
            depth = 0
    i += 1
if depth != 0:
    problems.append('brace: EOF 时深度 = %d' % depth)

# ---------- 2. 环境配对 ----------
beg = collections.Counter()
end = collections.Counter()
stack = []
for mo in re.finditer(r'\\(begin|end)\{([^{}]+)\}', tex):
    kind, name = mo.group(1), mo.group(2)
    if kind == 'begin':
        beg[name] += 1
        stack.append(name)
    else:
        end[name] += 1
        if not stack or stack[-1] != name:
            problems.append('env: \\end{%s} 与栈顶 %s 不匹配' % (name, stack[-1] if stack else '空'))
        else:
            stack.pop()
if stack:
    problems.append('env: 未闭合 ' + ','.join(stack))
for k in set(beg) | set(end):
    if beg[k] != end[k]:
        problems.append('env: %s begin=%d end=%d' % (k, beg[k], end[k]))

say('equation 环境: %d' % beg['equation'])
say('table 环境:    %d' % beg['table'])
say('tabular 环境:  %d' % beg['tabular'])
say('longtable 残留:%d' % beg['longtable'])
say('cite 数:       %d' % len(re.findall(r'\\cite[a-z]*\{', tex)))

# ---------- 3. 残留检查（排除注释行）----------
live = '\n'.join(l for l in tex.splitlines() if not l.lstrip().startswith('%'))
for pat, desc in [
    (r'\\includegraphics', '残留 \\includegraphics'),
    (r'\\label\{ux', '残留 pandoc 乱码 label'),
    (r'\\textbf\{表\d', '残留未转成 caption 的表标题'),
    (r'^\[\s*$', '残留 \\[ 显示公式'),
]:
    n = len(re.findall(pat, live, flags=re.M))
    if n:
        problems.append('%s: %d 处' % (desc, n))

# 行内公式 \( \) 必须成对
n_open = len(re.findall(r'\\\(', live))
n_close = len(re.findall(r'\\\)', live))
say('行内公式 \\( 开: %d  闭: %d' % (n_open, n_close))
if n_open != n_close:
    problems.append('行内公式不成对: \\( %d 个, \\) %d 个' % (n_open, n_close))

# ---------- 4. 中文逐段比对 ----------
body = tex[tex.index('\\begin{document}'):]
body = '\n'.join(l for l in body.splitlines() if not l.lstrip().startswith('%'))
body = body.replace('\\tbd{}', '待补充')

def cjk(s):
    return ''.join(re.findall(r'[\u4e00-\u9fff]', s))

tex_cjk = cjk(body)

blocks = [x for x in re.split(r'\n\s*\n', md) if x.strip()]
missing = []
for para in blocks:
    p = para.strip()
    p = re.sub(r'^\s*#{1,6}\s*', '', p)
    p = p.replace('**', '')
    p = re.sub(r'^表\d+[：: ]*', '', p)  # 表标题的“表N”前缀进了 \caption 之外的编号
    p = re.sub(r'^\s*[-*]\s+', '', p)
    p = re.sub(r'^\s*\d+\.\s+', '', p)
    p = p.replace('|', ' ').replace('`', '')
    c = cjk(p)
    if not c:
        continue
    if c == '摘要':      # 变成 abstract 环境
        continue
    if c not in tex_cjk:
        missing.append(p[:70])

say('')
say('md 非空块数: %d' % len(blocks))
say('未匹配段落: %d' % len(missing))
for p in missing[:15]:
    say('  MISS: ' + p)

say('')
say('=== 问题 %d 项 ===' % len(problems))
for p in problems:
    say(' ! ' + p)

io.open(REPORT, 'w', encoding='utf-8', newline='\n').write('\n'.join(out) + '\n')
print('report ->', REPORT, '| problems:', len(problems), '| missing:', len(missing))
