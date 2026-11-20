# -*- coding: utf-8 -*-
"""把 pandoc 产出的 _v2_body.tex 装配成可编译的 paper/main.tex。"""
import io, re

SRC = r'paper\_v2_body.tex'
DST = r'paper\main.tex'

body = io.open(SRC, encoding='utf-8').read()

# 1) 显示公式 \(\[ \]\) -> 带编号的 equation
def disp(mo):
    inner = mo.group(1).strip('\n')
    return '\\begin{equation}\n%s\n\\end{equation}' % inner

body, n_eq = re.subn(r'\\\[\n(.*?)\n\\\]', disp, body, flags=re.S)

# 2) 正文里的表号改为交叉引用（"表3 所示" / "如表6所示" / "在表1中给出" 等）
body, n_ref = re.subn(r'表(\d)(?=所示|给出|中|列出|可以)', lambda m: '表~\\ref{tab:%s}' % m.group(1), body)

# 3) 摘要：去掉 \section{摘要}，包进 abstract 环境
body = body.replace('\\section{摘要}\n\n', '\\begin{abstract}\n', 1)
kw = '\\textbf{关键词：}'
idx = body.index(kw)
end = body.index('\n', idx)
body = body[:end] + '\n\\end{abstract}\n' + body[end:]

# 4) 图模板（注释掉，放好图片再取消注释）
fig_tpl = r'''
% ======================================================================
% 图模板：把对应的 png/pdf 放进 paper/ 目录后，取消下面注释即可。
% 注意：三张图的 colorbar 范围要一致，否则审稿人会质疑可比性。
% ----------------------------------------------------------------------
% \begin{figure}[htbp]
%   \centering
%   \includegraphics[width=0.85\linewidth]{fig3_missing.png}
%   \caption{原始 PPI 风场及人工缺失示意}
%   \label{fig:3}
% \end{figure}
%
% \begin{figure}[htbp]
%   \centering
%   \includegraphics[width=0.95\linewidth]{fig4_completion.png}
%   \caption{不同方法的风场重构结果对比}
%   \label{fig:4}
% \end{figure}
%
% \begin{figure}[htbp]
%   \centering
%   \includegraphics[width=0.95\linewidth]{fig5_error.png}
%   \caption{不同方法的重构误差分布}
%   \label{fig:5}
% \end{figure}
%
% \begin{figure}[htbp]
%   \centering
%   \includegraphics[width=0.85\linewidth]{fig6_wedge.png}
%   \caption{典型连续方位射线缺失情况下的重构结果}
%   \label{fig:6}
% \end{figure}
% ======================================================================
'''

anchor = '对于可视化结果，应统一色标范围、坐标范围和缺失掩码，避免因绘图参数不同造成视觉比较偏差。'
if anchor in body:
    body = body.replace(anchor, anchor + '\n' + fig_tpl, 1)
else:
    print('WARN: 图模板插入锚点未找到')

# 5) R² 上标字符在部分西文字体里缺字形，统一改成数学写法
body = body.replace('R²', '$R^{2}$')

PREAMBLE = r'''% !TeX program = xelatex
% ======================================================================
%  测风激光雷达 PPI 风场重构与预测 —— 论文初稿（v2 结构）
%  编译：XeLaTeX（Overleaf: Menu -> Compiler -> XeLaTeX）
%  源文：paper/draft_v2.md（正文内容的唯一事实来源，改文字请先改 md）
%  生成：pandoc + paper/_tbl.py 装配，勿在此文件里做大段手改
% ======================================================================
\documentclass[UTF8,a4paper,12pt]{ctexart}

\usepackage{geometry}
\geometry{left=2.6cm,right=2.6cm,top=2.6cm,bottom=2.6cm}
\usepackage{amsmath,amssymb,bm}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{array}
\usepackage{caption}
\usepackage{xcolor}
\usepackage[hidelinks]{hyperref}

\captionsetup{font=small,labelsep=quad}
\renewcommand{\arraystretch}{1.15}

% 全文所有空缺统一红字标记；定稿前用 \renewcommand{\tbd}{} 一键消隐
\newcommand{\tbd}{\textcolor{red}{待补充}}

% pandoc 输出 \tightlist，plain LaTeX 里无定义，这里补上（否则编译报 undefined）
\providecommand{\tightlist}{%
  \setlength{\itemsep}{0pt}\setlength{\parskip}{0pt}}

\title{基于物理驱动重构与拓扑感知时空预测的\\测风激光雷达 PPI 风场缺失数据处理方法}
\author{（作者姓名）\quad （单位）}
\date{\today}

\begin{document}
\maketitle

'''

TAIL = '\n\\end{document}\n'

io.open(DST, 'w', encoding='utf-8', newline='\n').write(PREAMBLE + body.strip('\n') + TAIL)
print('equations:', n_eq, '->', DST)
