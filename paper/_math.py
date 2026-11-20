# -*- coding: utf-8 -*-
"""数学模式扫描：找出数学环境外出现的 _ ^ & $ ，这些是编译必然报错的位置。"""
import io, re

tex = io.open(r'paper\main.tex', encoding='utf-8').read()

# 先整体处理：把 equation 环境整段替换成占位符，再把 \(...\) 整段替换
def strip_eq(m):
    return '\n<!--EQ-->\n'
tmp = re.sub(r'\\begin\{equation\}.*?\\end\{equation\}', strip_eq, tex, flags=re.S)
tmp = re.sub(r'\\\(.*?\\\)', lambda m: '<!INLINE>', tmp, flags=re.S)
tmp = re.sub(r'(?<!\\)\$[^$]*\$', lambda m: '<!INLINE>', tmp, flags=re.S)

bad = []
for n, l in enumerate(tmp.splitlines(), 1):
    if l.lstrip().startswith('%'):
        continue
    s = re.sub(r'(?<!\\)%.*$', '', l)
    if '<!--EQ-->' in s:
        continue
    for m in re.finditer(r'(?<!\\)([_^&$])', s):
        ch = m.group(1)
        ctx = s[max(0, m.start() - 30):m.start() + 30].strip()
        bad.append((n, ch, ctx))

import collections
print('数学模式外可疑字符:', len(bad), dict(collections.Counter(b[1] for b in bad)))
for b in bad:
    if b[1] != '&':
        print(b)
