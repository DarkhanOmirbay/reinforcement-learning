#!/usr/bin/env python3
"""Flatten editable chapter sources into a standalone native-editor-compatible TeX file."""
from pathlib import Path
root=Path(__file__).resolve().parents[1]
order=['00_front.tex','01_lecture1.tex','02a_lecture2.tex','02b_contextual_assignment.tex','03_lecture3.tex','04_lecture4.tex','05a_lectures5_6.tex','05b_project1.tex','06a_lecture7.tex','06b_dqn_assignment.tex','90_appendices.tex']
missing=[n for n in order if not (root/'chapters'/n).exists()]
if missing: raise SystemExit('Missing chapters: '+', '.join(missing))
parts=[(root/'support/guide_preamble.tex').read_text()]
for name in order:
 parts.extend(['\n% BEGIN '+name+'\n',(root/'chapters'/name).read_text(),'\n% END '+name+'\n'])
parts.append('\n\\end{document}\n')
(root/'RL_Study_Guide.tex').write_text(''.join(parts))
print('Created standalone RL_Study_Guide.tex from',len(order),'chapter files.')
