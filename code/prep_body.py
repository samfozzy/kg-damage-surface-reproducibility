"""Convert manuscript.md into a docx-friendly body file.

Replaces LaTeX display equations with unicode renderings, inline math with unicode,
and figure placeholders with [[FIG n]] markers. Markdown tables pass through and are
parsed by build_docx.js.
"""
import re

src = open('manuscript.md').read()
front = src.split('## Abstract', 1)[1].split('## 1. Introduction', 1)[0]
# drop the author action box (rendered separately) and the horizontal rules
front = '\n'.join(l for l in front.split('\n')
                  if not l.strip().startswith('>') and l.strip() != '---')
open('manuscript_front.txt', 'w').write('## Abstract\n' + front)

body = src.split('## 1. Introduction', 1)[1]
body = '## 1. Introduction' + body

EQ = {
 1: 'g\u1d62,\u209c = \u03b2\u2081 T\u1d62,\u209c + \u03b2\u2082 T\u1d62,\u209c\u00b2 + \u03bc\u1d62 + \u03c0\u209c + \u03b3\u1d62 t + \u03b5\u1d62,\u209c',
 2: 'T* = \u2212 \u03b2\u2081 / (2 \u03b2\u2082)',
 3: 'g\u0303\u1d62,\u209c = g\u1d62,\u209c \u2212 \u011d\u1d62,\u209c(FE)   and   T\u0303\u1d62,\u209c = T\u1d62,\u209c \u2212 T\u0302\u1d62,\u209c(FE)',
 4: 'g\u0303\u0302 = [ \u03b1\u2080 + \u03b1\u2081 T\u0303 + \u03b1\u2082 T\u0303\u00b2 + \u03b1\u2083 T\u0303\u00b7T\u0304 ]  +  f_GBM( T\u0303, T\u0303\u208b\u2081, T\u0304, |lat|, ln y\u208b\u2081 )',
 5: 'm(T\u0304) = (1 / 2h) \u00b7 E[ f\u0302(T\u0303+h, T\u0304, \u00b7) \u2212 f\u0302(T\u0303\u2212h, T\u0304, \u00b7) ],   h = 0.5',
 6: 'D\u1d62(2) = \u222b m(u) du,  integrated from T\u1d62(now) to T\u1d62(now) + 2',
}

EQ7 = [
 'v\u1d62 ~ N(0, 1)                                    latent, time-invariant vulnerability',
 'T\u0304\u1d62 = 27 \u2212 0.30\u00b7|lat\u1d62| + N(0, 1.5)               baseline climate',
 'T\u0303\u1d62,\u209c ~ N(0, 0.40)                                weather deviation',
 'C\u1d62 = 0.9\u00b7v\u1d62 + N(0, 0.4)                          coastal risk  (TRUE, static)',
 'D\u1d62,\u209c = 0.7\u00b7v\u1d62 + 0.5\u00b7T\u0303\u1d62,\u209c + N(0, 0.6)              drought      (TRUE, time-varying)',
 'H\u1d62,\u209c = 1.2\u00b7T\u0303\u1d62,\u209c + N(0, 0.7);  W\u1d62,\u209c = 0.8\u00b7T\u0303\u1d62,\u209c + N(0, 0.9)      partial drivers',
 'R\u1d62,\u209c ~ AR(1), \u03c1 = 0.8                              placebo (time-varying)',
 'Y\u1d62,\u209c = \u03b8\u2081\u00b7T\u0303\u1d62,\u209c\u00b7(T\u0304\u1d62 \u2212 13) + \u03b8\u2082\u00b7v\u1d62 + \u03b8\u2083\u00b7D\u1d62,\u209c + N(0, \u03c3)',
]

# ---- display equations -------------------------------------------------------
def repl_display(m):
    tex = m.group(1)
    tag = re.search(r'\\tag\{(\d+)\}', tex)
    if tag and int(tag.group(1)) == 7:
        return '\n' + '\n'.join('EQ ' + l for l in EQ7) + '\nEQ (7)\n'
    if tag:
        n = int(tag.group(1))
        return '\nEQ %s          (%d)\n' % (EQ[n], n)
    return '\n'


body = re.sub(r'\$\$(.*?)\$\$', repl_display, body, flags=re.S)

# ---- inline math -------------------------------------------------------------
# nomenclature symbols must be matched before the generic rules strip their markup
INL = [
 (r'\$g_\{i,t\}\$', 'g\u1d62,\u209c'),
 (r'\$T_\{i,t\}\$', 'T\u1d62,\u209c'),
 (r'\$\\bar\{T\}_i\$', 'T\u0304\u1d62'),
 (r'\$\\Delta T_\{i,t\}\$', '\u0394T\u1d62,\u209c'),
 (r'\$\\tilde\{T\}_\{i,t\}\$', 'T\u0303\u1d62,\u209c'),
 (r'\$\\tilde\{g\}_\{i,t\}\$', 'g\u0303\u1d62,\u209c'),
 (r'\$\\beta_1,\\beta_2\$', '\u03b2\u2081, \u03b2\u2082'),
 (r'\$\\mu_i,\\pi_t,\\gamma_i t\$', '\u03bc\u1d62, \u03c0\u209c, \u03b3\u1d62t'),
 (r'\$m\(\\bar\{T\}\)\$', 'm(T\u0304)'),
 (r'\$D_i\(2\)\$', 'D\u1d62(2)'),
 (r'\$\\phi_j\$', '\u03c6\u2c7c'),
 (r'\$B\$', 'B'),

 (r'\$\\beta_2\$', '\u03b2\u2082'), (r'\$\\beta_1\$', '\u03b2\u2081'),
 (r'\$\\beta_1,\\beta_2\$', '\u03b2\u2081, \u03b2\u2082'),
 (r'\$T\^\\ast\$', 'T*'), (r'\$T\^\\ast = -\\frac\{\\beta_1\}\{2\\beta_2\}\$', 'T* = \u2212\u03b2\u2081/(2\u03b2\u2082)'),
 (r'\$R\^2\$', 'R\u00b2'), (r'\$\\Delta R\^2\$', '\u0394R\u00b2'),
 (r'\$T\^2\$', 'T\u00b2'), (r'\$\\rho\$', '\u03c1'),
 (r'\$\\bar\{T\}\^\{\\text\{area\}\}_i\$', 'T\u0304\u1d62(area)'),
 (r'\$\\bar\{T\}\^\{\\text\{city\}\}_i\$', 'T\u0304\u1d62(city)'),
 (r'\$\\bar\{T\}_i\$', 'T\u0304\u1d62'), (r'\$\\bar\{T\}\$', 'T\u0304'),
 (r'\$\\tilde\{T\}\\bar\{T\}\$', 'T\u0303\u00b7T\u0304'),
 (r'\$\\tilde\{T\}\$', 'T\u0303'), (r'\$\\tilde\{g\}\$', 'g\u0303'),
 (r'\$\\text\{sd\}\(\\tilde\{g\}\) = 5\.88\$', 'sd(g\u0303) = 5.88'),
 (r'\$\\text\{sd\}\(\\tilde\{T\}\) = 0\.354\$', 'sd(T\u0303) = 0.354'),
 (r'\$\\mu_i\$', '\u03bc\u1d62'), (r'\$\\pi_t\$', '\u03c0\u209c'), (r'\$\\gamma_i t\$', '\u03b3\u1d62t'),
 (r'\$\\theta_1\$', '\u03b8\u2081'), (r'\$\\theta_2\$', '\u03b8\u2082'), (r'\$\\theta_3\$', '\u03b8\u2083'),
 (r'\$\\sigma\$', '\u03c3'), (r'\$v_i\$', 'v\u1d62'), (r'\$C_i\$', 'C\u1d62'),
 (r'\$R_\{i,t\}\$', 'R\u1d62,\u209c'), (r'\$\\phi_j\$', '\u03c6\u2c7c'),
 (r'\$\|\\phi_j\|\$', '|\u03c6\u2c7c|'), (r'\$\|\\text\{lat\}\|\$', '|lat|'),
 (r'\$n = 7\{,\}782\$', 'n = 7,782'), (r'\$n = 8\{,\}852\$', 'n = 8,852'),
 (r'\$b = 1,\\dots,500\$', 'b = 1, \u2026, 500'),
 (r'\$B = 500\$', 'B = 500'), (r'\$h = 0\.5\$', 'h = 0.5'),
 (r'\$p < 0\.05\$', 'p < 0.05'), (r'\$\|z\| > 4\$', '|z| > 4'),
 (r'\$z = -5\.5\$', 'z = \u22125.5'),
 (r'\$\\beta_2 < 0\$', '\u03b2\u2082 < 0'),
 (r'\$T_i\^\{\\text\{now\}\}\$', 'T\u1d62(now)'),
 (r'\$m\(\\bar\{T\}\)\$', 'm(T\u0304)'), (r'\$D_i\(2\)\$', 'D\u1d62(2)'),
]
for pat, rep in INL:
    body = re.sub(pat, rep, body)

# generic fallback: strip any remaining $...$ delimiters and common LaTeX commands
def strip_tex(m):
    s = m.group(1)
    s = re.sub(r'\\(text|mathrm|bar|tilde|hat|ast|,)', '', s)
    s = s.replace('\\', '').replace('{', '').replace('}', '')
    return s


body = re.sub(r'\$([^$]+)\$', strip_tex, body)

# ---- protect the T* symbol from being read as italic markup in Word ----------
body = body.replace('T*', 'T\u2217')

# ---- figures -----------------------------------------------------------------
body = re.sub(r'\*\*\[Figure (\d+) here\]\*\*', lambda m: '[[FIG %s]]' % m.group(1), body)

# ---- tidy --------------------------------------------------------------------
body = body.replace('---', '')
body = re.sub(r'\n{3,}', '\n\n', body)
open('manuscript_body.txt', 'w').write(body)

# apply the same LaTeX/unicode cleanup to the front matter
fr = open('manuscript_front.txt').read()
fr = re.sub(r'\$\$(.*?)\$\$', repl_display, fr, flags=re.S)
for pat, rep in INL:
    fr = re.sub(pat, rep, fr)
fr = re.sub(r'\$([^$]+)\$', strip_tex, fr)
fr = fr.replace('T*', 'T\u2217')
fr = re.sub(r'\n{3,}', '\n\n', fr)
open('manuscript_front.txt', 'w').write(fr)
print('front matter written: %d words' % len(fr.split()))
print('body written: %d lines, %d words' % (len(body.split('\n')), len(body.split())))
print('remaining $ signs:', body.count('$'))
print('remaining backslashes:', body.count('\\'))
