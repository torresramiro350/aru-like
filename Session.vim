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
badd +1 ~/HAWC_analysis/aru-like/aru_like/response/response.py
badd +12 aru_like/maptrees/read_dailymaps.py
badd +20 ~/HAWC_analysis/aru-like/aru_like/maptrees/save_smoothed_map.py
badd +65 ~/HAWC_analysis/aru-like/README.md
badd +12 ~/HAWC_analysis/aru-like/aru_like/typing/types_catalog.py
badd +10 aru_like/typing/__init__.py
badd +56 pyproject.toml
badd +1 health://
badd +1 ~/HAWC_analysis/aru-like/pyrightconfig.json
badd +32 ~/HAWC_analysis/aru-like/aru_like/processing/skymap_processing.py
argglobal
%argdel
edit ~/HAWC_analysis/aru-like/pyrightconfig.json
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
exe 'vert 1resize ' . ((&columns * 118 + 119) / 238)
exe 'vert 2resize ' . ((&columns * 119 + 119) / 238)
argglobal
balt pyproject.toml
setlocal fdm=manual
setlocal fde=0
setlocal fmr={{{,}}}
setlocal fdi=#
setlocal fdl=99
setlocal fml=1
setlocal fdn=20
setlocal fen
silent! normal! zE
1,9fold
let &fdl = &fdl
let s:l = 2 - ((1 * winheight(0) + 26) / 52)
if s:l < 1 | let s:l = 1 | endif
keepjumps exe s:l
normal! zt
keepjumps 2
normal! 0
wincmd w
argglobal
if bufexists(fnamemodify("~/HAWC_analysis/aru-like/aru_like/maptrees/save_smoothed_map.py", ":p")) | buffer ~/HAWC_analysis/aru-like/aru_like/maptrees/save_smoothed_map.py | else | edit ~/HAWC_analysis/aru-like/aru_like/maptrees/save_smoothed_map.py | endif
if &buftype ==# 'terminal'
  silent file ~/HAWC_analysis/aru-like/aru_like/maptrees/save_smoothed_map.py
endif
balt ~/HAWC_analysis/aru-like/aru_like/processing/skymap_processing.py
setlocal fdm=manual
setlocal fde=0
setlocal fmr={{{,}}}
setlocal fdi=#
setlocal fdl=99
setlocal fml=1
setlocal fdn=20
setlocal fen
silent! normal! zE
9,14fold
19,26fold
27,63fold
66,68fold
80,82fold
80,90fold
69,90fold
19,90fold
93,95fold
96,113fold
125,128fold
124,129fold
123,129fold
116,129fold
93,130fold
let &fdl = &fdl
let s:l = 20 - ((19 * winheight(0) + 26) / 52)
if s:l < 1 | let s:l = 1 | endif
keepjumps exe s:l
normal! zt
keepjumps 20
normal! 0
wincmd w
2wincmd w
exe 'vert 1resize ' . ((&columns * 118 + 119) / 238)
exe 'vert 2resize ' . ((&columns * 119 + 119) / 238)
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
