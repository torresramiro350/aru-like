let SessionLoad = 1
let s:so_save = &g:so | let s:siso_save = &g:siso | setg so=0 siso=0 | setl so=-1 siso=-1
let v:this_session=expand("<sfile>:p")
silent only
silent tabonly
cd ~/HAWC_analysis/aru-like
if expand('%') == '' && !&modified && line('$') <= 1 && getline(1) == ''
  let s:wipebuf = bufnr('%')
endif
let s:shortmess_save = &shortmess
if &shortmess =~ 'A'
  set shortmess=aoOA
else
  set shortmess=aoO
endif
badd +1 ~/HAWC_analysis/aru-like/aru_like/smoothing/top_hat_smoothing.py
badd +1 ~/HAWC_analysis/aru-like/README.md
badd +57 ~/HAWC_analysis/aru-like/pyproject.toml
badd +73 ~/HAWC_analysis/aru-like/aru_like/processing/skymap_processing.py
badd +44 health://
badd +172 ~/HAWC_analysis/aru-like/aru_like/scripts/map_smoothing.py
argglobal
%argdel
edit ~/HAWC_analysis/aru-like/aru_like/smoothing/top_hat_smoothing.py
let s:save_splitbelow = &splitbelow
let s:save_splitright = &splitright
set splitbelow splitright
wincmd _ | wincmd |
vsplit
1wincmd h
wincmd w
let &splitbelow = s:save_splitbelow
let &splitright = s:save_splitright
wincmd t
let s:save_winminheight = &winminheight
let s:save_winminwidth = &winminwidth
set winminheight=0
set winheight=1
set winminwidth=0
set winwidth=1
exe 'vert 1resize ' . ((&columns * 119 + 119) / 238)
exe 'vert 2resize ' . ((&columns * 118 + 119) / 238)
argglobal
setlocal fdm=manual
setlocal fde=0
setlocal fmr={{{,}}}
setlocal fdi=#
setlocal fdl=99
setlocal fml=1
setlocal fdn=20
setlocal fen
silent! normal! zE
13,22fold
12,26fold
29,35fold
36,52fold
53,54fold
55,56fold
57,58fold
29,68fold
73,80fold
72,81fold
84,86fold
87,95fold
84,96fold
99,107fold
108,143fold
154,156fold
99,158fold
161,168fold
169,193fold
205,213fold
204,215fold
217,218fold
161,224fold
let &fdl = &fdl
let s:l = 24 - ((23 * winheight(0) + 27) / 54)
if s:l < 1 | let s:l = 1 | endif
keepjumps exe s:l
normal! zt
keepjumps 24
normal! 036|
wincmd w
argglobal
if bufexists(fnamemodify("~/HAWC_analysis/aru-like/pyproject.toml", ":p")) | buffer ~/HAWC_analysis/aru-like/pyproject.toml | else | edit ~/HAWC_analysis/aru-like/pyproject.toml | endif
if &buftype ==# 'terminal'
  silent file ~/HAWC_analysis/aru-like/pyproject.toml
endif
balt ~/HAWC_analysis/aru-like/aru_like/scripts/map_smoothing.py
setlocal fdm=manual
setlocal fde=0
setlocal fmr={{{,}}}
setlocal fdi=#
setlocal fdl=99
setlocal fml=1
setlocal fdn=20
setlocal fen
silent! normal! zE
2,5fold
11,26fold
1,27fold
28,31fold
32,35fold
36,39fold
40,42fold
43,46fold
47,54fold
55,57fold
let &fdl = &fdl
let s:l = 57 - ((32 * winheight(0) + 27) / 54)
if s:l < 1 | let s:l = 1 | endif
keepjumps exe s:l
normal! zt
keepjumps 57
normal! 047|
wincmd w
exe 'vert 1resize ' . ((&columns * 119 + 119) / 238)
exe 'vert 2resize ' . ((&columns * 118 + 119) / 238)
tabnext 1
if exists('s:wipebuf') && len(win_findbuf(s:wipebuf)) == 0 && getbufvar(s:wipebuf, '&buftype') isnot# 'terminal'
  silent exe 'bwipe ' . s:wipebuf
endif
unlet! s:wipebuf
set winheight=1 winwidth=20
let &shortmess = s:shortmess_save
let &winminheight = s:save_winminheight
let &winminwidth = s:save_winminwidth
let s:sx = expand("<sfile>:p:r")."x.vim"
if filereadable(s:sx)
  exe "source " . fnameescape(s:sx)
endif
let &g:so = s:so_save | let &g:siso = s:siso_save
set hlsearch
nohlsearch
doautoall SessionLoadPost
unlet SessionLoad
" vim: set ft=vim :
